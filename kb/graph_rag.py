"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    # 1. nhãn Symbol / Entity xuất hiện trong câu hỏi, nhãn dài xét trước
    by_label: dict[str, list[str]] = {}
    for n, d in g.nodes(data=True):
        if not n.startswith(("sym:", "ent:")):
            continue
        label = canon(d.get("label") or n.split(":", 1)[1])
        if not label or (" " not in label and len(label) < 4):    # nhãn một từ phải >= 4 ký tự
            continue
        by_label.setdefault(label, []).append(n)

    text = question.lower()
    matched: list[str] = []
    for label in sorted(by_label, key=len, reverse=True):
        # (?<![\w.]) / (?!\w|\.\w): không có chữ/số hay "a.b" sát hai bên, nên "chart" không khớp bên trong
        # "chart.layout", nhưng dấu chấm cuối câu ("... chart.") vẫn được chấp nhận.
        pattern = rf"(?<![\w.]){re.escape(label)}(?!\w|\.\w)"
        if re.search(pattern, text):
            matched.extend(by_label[label])
            # che đoạn đã khớp để nhãn ngắn hơn không khớp lại ("map mode" rồi tới "mode")
            text = re.sub(pattern, lambda m: "\x00" * len(m.group(0)), text)

    # 2. trang của các chunk BM25 tốt nhất; lấy dư vì nhiều chunk đầu có thể cùng một trang
    pages: list[str] = []
    for hit in get_retriever().search(question, k_pages * 5):
        node = f"page:{hit['slug']}"
        if node in g and node not in pages:
            pages.append(node)
            if len(pages) >= k_pages:
                break
    return list(dict.fromkeys(matched + pages))


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    hub_degree = HUB_DEGREE          # đọc lúc chạy: graph_rag.HUB_DEGREE = 10**9 để tắt hub cut-off
    seed_set = {s for s in start if s in g}
    visited = set(seed_set)
    frontier = [s for s in dict.fromkeys(start) if s in g]
    seen_edges: set[tuple] = set()
    edges: list[tuple] = []
    for _ in range(hops):
        nxt = []
        for n in frontier:
            if n not in seed_set and g.degree(n) > hub_degree:      # hub: tới được, không mở rộng tiếp
                continue
            for u, v, k, d in list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True)):
                if d.get("relation") in SKIP_RELATIONS:
                    continue
                if (u, v, k) not in seen_edges:                    # MultiDiGraph: khoá là (u, v, key)
                    seen_edges.add((u, v, k))
                    edges.append((u, v, d))
                other = v if u == n else u
                if other not in visited:
                    visited.add(other)
                    nxt.append(other)
        frontier = nxt
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_tokens = set(tokenize(question))
    keep = [(u, v, d) for u, v, d in edges
            if d.get("layer") == "llm" or d.get("relation") in {"RELATED", "LINKS_TO", "MENTIONS"}]
    keep.sort(key=lambda e: -_edge_score(e[2], q_tokens, g, e[0], e[1]))      # sort ổn định
    keep = keep[:MAX_FACTS]

    lines, cited = [], {}
    for u, v, d in keep:
        srcs = _fact_sources(u, v, d)
        line = f"{_label(g, u)} -[{d.get('relation')}]-> {_label(g, v)}   " + " ".join(f"[{s}]" for s in srcs)
        if d.get("layer") == "llm" and d.get("evidence"):
            line += f' "{d["evidence"]}"'
        lines.append(line)
        # trang được fact "nhắc tới" qua source hoặc qua đầu cạnh page: (LINKS_TO a->b nhắc cả b)
        for s in set(srcs) | {n.split(":", 1)[1] for n in (u, v) if n.startswith("page:")}:
            cited[s] = cited.get(s, 0) + 1

    # Passages: mọi trang đã tới được, xếp theo số fact trích nó, hoà thì theo điểm BM25 của chunk tốt
    # nhất thuộc chính trang đó (không dùng search(question, 6): đó là top toàn corpus).
    retriever = get_retriever()
    scores = retriever.bm25.scores(tokenize(question))
    best: dict[str, int] = {}
    for i, c in enumerate(retriever.chunks):
        if c["slug"] not in best or scores[i] > scores[best[c["slug"]]]:
            best[c["slug"]] = i
    reached = [n.split(":", 1)[1] for n in nodes if n.startswith("page:")]
    reached = [s for s in reached if s in best]
    reached.sort(key=lambda s: (-cited.get(s, 0), -scores[best[s]], s))
    top = reached[:MAX_PAGES]
    passages = [f"[{s}] {retriever.chunks[best[s]]['text']}" for s in top]

    parts = []
    if lines:
        parts.append("Facts from the knowledge graph:\n" + "\n".join(lines))
    if passages:
        parts.append("Passages:\n" + "\n\n".join(passages))
    # pages = chỉ các trang có passage: page_recall (Part 7) đo trang gold có NỘI DUNG trong ngữ cảnh hay
    # không; một trang chỉ xuất hiện làm nguồn của một dòng fact thì chưa đưa nội dung của nó vào.
    return "\n\n".join(parts), top


def _fact_sources(u: str, v: str, d: dict) -> list[str]:
    """Slug(s) to cite for an edge. Derived edges (RELATED: source="derived") cite their page endpoints,
    so the generator never sees a fake citation like [derived]."""
    src = d.get("source")
    if src and src not in ("derived", "similar", "api"):
        return [src]
    return [n.split(":", 1)[1] for n in (u, v) if n.startswith("page:")]


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])