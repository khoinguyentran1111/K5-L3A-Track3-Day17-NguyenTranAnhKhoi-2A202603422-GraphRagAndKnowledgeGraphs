"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """
    slugs = {p["slug"] for p in pages}
    for p in pages:
        g.add_node(f"page:{p['slug']}", type="Page", label=p["title"], title=p["title"],
                   section=p.get("section", ""))

    def edge(u: str, v: str, relation: str, source: str) -> None:
        g.add_edge(u, v, relation=relation, layer="deterministic", source=source)

    for p in pages:
        slug, node = p["slug"], f"page:{p['slug']}"
        if sec := p.get("section"):
            if f"section:{sec}" not in g:
                g.add_node(f"section:{sec}", type="Section", label=sec)
            edge(node, f"section:{sec}", "IN_SECTION", slug)
        nxt = p.get("next")
        if nxt in slugs and nxt != slug:
            edge(node, f"page:{nxt}", "NEXT", slug)
        for target in dict.fromkeys(p.get("links") or []):       # bỏ link trùng; bỏ link tới chính nó
            if target in slugs and target != slug:
                edge(node, f"page:{target}", "LINKS_TO", slug)
        for sym in dict.fromkeys(s.strip() for s in p.get("symbols") or [] if s and s.strip()):
            sym_node = f"sym:{sym}"                               # giữ nguyên hoa/thường, không canon()
            if sym_node not in g:
                g.add_node(sym_node, type="Symbol", label=sym)
                # MEMBER_OF chỉ thêm một lần, lúc tạo node symbol. Object = phần trước dấu chấm ĐẦU TIÊN,
                # nên a.b.c -> obj:a (GraphNexus.mode.x thuộc GraphNexus, không tạo obj trung gian).
                if "." in sym and (obj := sym.split(".", 1)[0]):
                    if f"obj:{obj}" not in g:
                        g.add_node(f"obj:{obj}", type="Object", label=obj)
                    edge(sym_node, f"obj:{obj}", "MEMBER_OF", "api")
            edge(node, sym_node, "MENTIONS", slug)


# ------------------------------------------------------------------ (b) layer
def extract_triples(page: dict) -> list[dict]:
    """Call the strong model with EXTRACT_SYSTEM on one page and return only VALID triples:
    relation in RELATIONS, non-empty head/tail, evidence_ok(...) True. Unknown types become
    "Feature". Add "source": page slug to every triple."""
    prompt = f"Title: {page['title']}\nSlug: {page['slug']}\n\n{page['markdown'][:PROMPT_CHARS]}"
    text = llm.chat(prompt, system=EXTRACT_SYSTEM, tier="strong", max_tokens=3000)
    data = llm.parse_json(text, default=[])
    if isinstance(data, dict):                    # {"triples": [...]}, hoặc một triple đơn lẻ
        data = [data] if "relation" in data else \
            data.get("triples") or next((v for v in data.values() if isinstance(v, list)), [])
    if not isinstance(data, list):
        data = []

    kept, rejected = [], []
    types = {t.lower(): t for t in ENTITY_TYPES}
    for raw in data:
        if not isinstance(raw, dict):
            rejected.append(("malformed", raw))
            continue
        relation = str(raw.get("relation") or "").strip().upper().replace(" ", "_")
        head, tail = str(raw.get("head") or "").strip(), str(raw.get("tail") or "").strip()
        evidence = str(raw.get("evidence") or "").strip()
        # thứ tự kiểm tra: ontology -> rỗng -> evidence; mỗi triple chỉ bị tính cho lý do đầu tiên
        if relation not in RELATIONS:
            rejected.append(("ontology", raw))
        elif not head or not tail:
            rejected.append(("empty", raw))
        elif not evidence_ok(evidence, page["markdown"]):
            rejected.append(("evidence", raw))
        elif len(kept) >= 12:
            rejected.append(("over_limit", raw))
        else:
            # type lạ -> "Feature" (theo docstring): type chỉ là thuộc tính node, còn fact nằm ở
            # relation + evidence, nên loại cả triple vì type sai sẽ mất fact đúng.
            ht = types.get(str(raw.get("head_type") or "").strip().lower(), "Feature")
            tt = types.get(str(raw.get("tail_type") or "").strip().lower(), "Feature")
            kept.append({"head": head, "head_type": ht, "relation": relation, "tail": tail, "tail_type": tt,
                         "evidence": evidence, "source": page["slug"]})
    _log_rejected(page["slug"], len(data), kept, rejected)
    return kept


PROMPT_CHARS = 12000          # chặn chi phí với trang rất dài; evidence vẫn được kiểm trên cả trang
REJECTED_FILE = config.OUT / "triples_rejected.jsonl"
REJECTED = Counter()          # số triple theo lý do trong tiến trình hiện tại (kể cả "accepted")
_LOCK = threading.Lock()      # extract_triples chạy song song qua llm.imap


def _stub_provider() -> bool:
    # cùng thứ tự ưu tiên với llm.chat: biến môi trường trước (test dùng monkeypatch.setenv), config sau
    provider = os.getenv("LLM_PROVIDER", getattr(config, "LLM_PROVIDER", ""))
    return str(provider or "").strip().lower() == "stub"


def _log_rejected(slug: str, total: int, kept: list, rejected: list) -> None:
    """Lưu lý do bị loại ra file, vì triples.jsonl chỉ giữ triple hợp lệ. Không ghi khi chạy LLM stub
    (pytest), để dữ liệu giả không lẫn vào thống kê thật."""
    with _LOCK:
        REJECTED["returned"] += total
        REJECTED["accepted"] += len(kept)
        REJECTED.update(reason for reason, _ in rejected)
        if _stub_provider():
            return
        with REJECTED_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"source": slug, "returned": total, "accepted": len(kept),
                                "rejected": [{"reason": r, "triple": t} for r, t in rejected]},
                               ensure_ascii=False) + "\n")


_INVALID = ("ontology", "evidence", "empty", "malformed")   # triple sai thật sự


def rejection_stats(valid_slugs: set[str] | None = None) -> dict:
    """Tỉ lệ triple bị loại theo lý do, đọc từ out/triples_rejected.jsonl.

    - chỉ đếm source là slug có trong corpus (bỏ trang giả của test, ví dụ "a");
    - mỗi trang chỉ lấy dòng mới nhất (chạy lại một trang không bị đếm hai lần);
    - "truncated" (vượt 12 triple) KHÔNG tính là bị loại: triple đó hợp lệ, chỉ bị cắt bớt.
    Tỉ lệ tính trên số triple model trả về.
    """
    if not REJECTED_FILE.exists():
        return {}
    valid = valid_slugs if valid_slugs is not None else {p["slug"] for p in load_pages()}
    latest = {}
    for line in REJECTED_FILE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["source"] in valid:
            latest[row["source"]] = row
    c = Counter(dict.fromkeys(("returned", "accepted", *_INVALID, "over_limit"), 0))
    for row in latest.values():
        c["returned"] += row["returned"]
        c["accepted"] += row["accepted"]
        c.update(r["reason"] for r in row["rejected"])
    n = c["returned"] or 1
    pct = lambda k: round(100 * k / n, 1)
    invalid = sum(c[k] for k in _INVALID)
    return {"pages": len(latest), "returned": c["returned"], "accepted": c["accepted"],
            "truncated": c["over_limit"], "rejected": invalid,
            **{k: c[k] for k in _INVALID},
            "pct_rejected_ontology": pct(c["ontology"]), "pct_rejected_evidence": pct(c["evidence"]),
            "pct_rejected_other": pct(c["empty"] + c["malformed"]), "pct_rejected_total": pct(invalid),
            "pct_truncated": pct(c["over_limit"]), "pct_accepted": pct(c["accepted"])}


def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text(encoding="utf-8"))) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a", encoding="utf-8") as f:
            for page, triples in zip(todo, llm.imap(extract_triples, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)), encoding="utf-8")
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    # 1. MENTIONED_IN: lấy danh sách cạnh llm ra trước (không thêm cạnh khi đang duyệt g.edges)
    llm_edges = [(u, v, d["source"]) for u, v, d in g.edges(data=True) if d.get("layer") == "llm"]
    seen = set()
    for u, v, src in llm_edges:
        page = f"page:{src}"
        if page not in g:
            continue
        for ent in (u, v):
            if (ent, page) not in seen:                       # một lần cho mỗi cặp (entity, page)
                seen.add((ent, page))
                g.add_edge(ent, page, relation="MENTIONED_IN", layer="derived", source=src)

    # 2. RELATED: concepts của trang = symbol qua MENTIONS (ra) + entity qua MENTIONED_IN (vào),
    #    tính SAU khi đã thêm MENTIONED_IN.
    concepts = _page_concepts(g)
    by_concept: dict[str, set[str]] = defaultdict(set)
    for page, cs in concepts.items():
        for c in cs:
            by_concept[c].add(page)
    shared = Counter()
    for ps in by_concept.values():
        for a in ps:
            for b in ps:
                if a < b:
                    shared[(a, b)] += 1
    for (a, b), n in shared.items():
        if n >= min_shared:
            for u, v in ((a, b), (b, a)):
                g.add_edge(u, v, relation="RELATED", layer="derived", source="derived", weight=n)


def _page_concepts(g: nx.MultiDiGraph) -> dict[str, set[str]]:
    concepts: dict[str, set[str]] = {}
    for page, d in g.nodes(data=True):
        if d.get("type") != "Page":
            continue
        cs = {v for _, v, e in g.out_edges(page, data=True) if e.get("relation") == "MENTIONS"}
        cs |= {u for u, _, e in g.in_edges(page, data=True) if e.get("relation") == "MENTIONED_IN"}
        concepts[page] = cs
    return concepts


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    pages_of: dict[str, set[str]] = defaultdict(set)
    for page, cs in _page_concepts(g).items():
        for c in cs:
            pages_of[c].add(page)
    by_type: dict[str, list[str]] = defaultdict(list)
    for node, ps in pages_of.items():
        if len(ps) >= min_pages:
            by_type[g.nodes[node].get("type")].append(node)
    pairs = 0
    for nodes in by_type.values():
        nodes.sort()
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                j = len(pages_of[a] & pages_of[b]) / len(pages_of[a] | pages_of[b])
                if j >= min_jaccard:
                    pairs += 1
                    for u, v in ((a, b), (b, a)):
                        g.add_edge(u, v, relation="SIMILAR_TO", layer="similar", weight=round(j, 2),
                                   source="similar")
    return pairs


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls:                     # every triple came from out/triples.jsonl: keep the cost that
            prev = _load_index_costs().get("graph", {})          # was paid when they were extracted
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))