"""Part 3 — Agentic retrieval with a *sufficient context* check.

Flat RAG retrieves once and hopes. Here a cheap controller model looks at the evidence
gathered so far and decides (Joren et al., "Sufficient Context", ICLR 2025):

    sufficient?  -> answer
    otherwise    -> one more action: search(new query) | open_page(slug) | follow_links(slug)

until the evidence is sufficient or the step budget runs out.

    python -m kb.agentic_rag "Can I use the 3D view together with map mode?"
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache

from . import llm
from .crawl import load_pages
from .flat_rag import format_chunks, generate
from .retriever import get_retriever

MAX_EVIDENCE_CHARS = 14000      # what the controller and the generator get to see
PAGE_CHARS = 5000               # open_page truncates long pages

JUDGE_SYSTEM = """You control retrieval for a question-answering agent over the Graph Nexus SDK docs.
Look at the question and the evidence collected so far. Evidence is SUFFICIENT only if a careful reader
could answer EVERY part of the question from it alone, without guessing.

Reply with one JSON object and nothing else:
{"sufficient": true|false,
 "missing": "<which part of the question is not yet supported; empty if sufficient>",
 "action": "answer" | "search" | "open_page" | "follow_links",
 "arg": "<search query, or a page slug from the evidence>"}

Actions:
- search: keyword search with a NEW query (name the API symbol or feature for the missing part).
- open_page: read the full page when a snippet is cut off or a section is clearly relevant.
- follow_links: list the pages a given page links to, when the answer is probably one hop away.
- answer: only when sufficient.
Tips: multi-part questions usually need one search per part. For "does X need / support Y" questions,
look for a second page that confirms or contradicts the first. Never repeat a previous action."""


@lru_cache(maxsize=1)
def _pages() -> dict[str, dict]:
    return {p["slug"]: p for p in load_pages()}


# --------------------------------------------------------------------------- tools
def tool_search(query: str, k: int = 4) -> list[dict]:
    return [{"id": c["id"], "slug": c["slug"], "text": c["text"]} for c in get_retriever().search(query, k)]


def tool_open_page(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    return [{"id": f"{page['slug']}#page", "slug": page["slug"],
             "text": f"{page['title']} (full page)\n\n{page['markdown'][:PAGE_CHARS]}"}]


def tool_follow_links(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    lines = [f"- {s}: {_pages()[s]['title']}" for s in page["links"] if s in _pages()]
    if page.get("next") in _pages():
        lines.append(f"- {page['next']}: {_pages()[page['next']]['title']} (next page)")
    return [{"id": f"{page['slug']}#links", "slug": page["slug"],
             "text": f"Pages linked from {page['slug']}:\n" + "\n".join(lines)}]


TOOLS = {"search": tool_search, "open_page": tool_open_page, "follow_links": tool_follow_links}


def _context(evidence: dict[str, dict]) -> str:
    text = format_chunks(list(evidence.values()))
    return text[-MAX_EVIDENCE_CHARS:] if len(text) > MAX_EVIDENCE_CHARS else text


# --------------------------------------------------------------------------- agent
def judge(question: str, evidence: dict[str, dict], history: list[dict]) -> dict:
    """Ask the fast model for a sufficiency verdict + next action. Always returns a dict with
    keys sufficient (bool), missing (str), action (str), arg (str)."""
    slugs = list(dict.fromkeys(item["slug"] for item in evidence.values()))
    # lần search ban đầu luôn đứng đầu, kể cả khi history đã có bước khác
    done = [f"- search({question}) -> initial search, already in the evidence"]
    done += [f"- {h.get('action')}({h.get('arg', '')}) -> {len(h.get('added') or [])} new items"
             for h in history if h.get("action") != "answer"]
    prompt = (
        f"QUESTION:\n{question}\n\n"
        f"PREVIOUS ACTIONS (do NOT repeat any of them):\n" + "\n".join(done) + "\n\n"
        f"PAGE SLUGS AVAILABLE FOR open_page / follow_links:\n" + (", ".join(slugs) or "(none)") + "\n\n"
        f"EVIDENCE:\n{_context(evidence) or '(no evidence yet)'}\n\n"
        "Reply with the JSON object only."
    )
    text = llm.chat(prompt, system=JUDGE_SYSTEM, tier="fast", max_tokens=300)
    return _normalize_verdict(llm.parse_json(text, default={}))


# Fallback khi output của judge không dùng được (không phải JSON, action lạ):
#   sufficient=False -> không bao giờ "giả vờ" là đủ bằng chứng; tín hiệu selective generation vẫn trung thực.
#   action="answer"  -> dừng loop thay vì search(question): search lại đúng câu hỏi gốc sẽ trả về
#                       đúng các chunk của lần search đầu, không thêm gì mới, loop cũng dừng vì "stuck"
#                       nhưng tốn thêm một lượt tool. Controller đã trả rác một lần thì nhiều khả năng
#                       trả rác tiếp, nên dừng sớm tiết kiệm lời gọi LLM hơn là thử lại.
_FALLBACK = {"sufficient": False, "missing": "judge output could not be parsed", "action": "answer", "arg": ""}


def _to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):                       # bool("false") == True, nên xử lý chuỗi riêng
        return v.strip().lower() in ("true", "yes", "1")
    if isinstance(v, (int, float)):
        return v != 0
    return False


def _normalize_verdict(data) -> dict:
    if not isinstance(data, dict) or not data:
        return dict(_FALLBACK)
    sufficient = _to_bool(data.get("sufficient"))
    action = str(data.get("action") or "").strip().lower()
    arg = data.get("arg")
    arg = "" if arg is None else str(arg).strip()
    missing = str(data.get("missing") or "").strip()
    if sufficient:                               # đủ bằng chứng thì luôn trả lời, bỏ qua action khác
        return {"sufficient": True, "missing": "", "action": "answer", "arg": ""}
    if action != "answer" and action not in TOOLS:
        return {**_FALLBACK, "missing": missing or _FALLBACK["missing"]}
    return {"sufficient": False, "missing": missing, "action": action, "arg": arg}


REFUSAL = "The documentation does not cover this."


def answer(question: str, max_steps: int = 4, abstain: bool = False) -> dict:
    """Run the loop. Returns {answer, pages, steps, sufficient, trace, context_tokens}.

    1. Start with tool_search(question).
    2. Up to max_steps times: verdict = judge(...); append it to the trace; stop if it says answer;
       otherwise run TOOLS[action](arg) and add new items to the evidence (dedupe by id).
       If an action adds nothing new, stop (the agent is stuck).
    3. generate(question, context). Record whether the last verdict was sufficient: that is the
       signal for *selective generation* (you may abstain when it is False).

    abstain=True: khi verdict cuối chưa đủ thì trả REFUSAL thay vì gọi generator (tắt mặc định).
    """
    evidence: dict[str, dict] = {}

    def add(items: list[dict]) -> list[str]:
        new = []
        for item in items:
            if item["id"] not in evidence:          # dedupe theo id
                evidence[item["id"]] = item
                new.append(item["id"])
        return new

    add(tool_search(question))                      # bước 0: không tính vào steps
    trace: list[dict] = []
    sufficient = False
    for _ in range(max_steps):
        verdict = judge(question, evidence, trace)
        step = {**verdict, "added": [], "stop": ""}
        trace.append(step)
        sufficient = verdict["sufficient"]
        if verdict["action"] == "answer":
            step["stop"] = "answer"
            break
        if not verdict["arg"]:
            step["stop"] = "empty arg"
            break
        step["added"] = add(TOOLS[verdict["action"]](verdict["arg"]))
        if not step["added"]:
            step["stop"] = "stuck"                  # hành động không thêm bằng chứng mới
            break
    else:
        if trace:
            trace[-1]["stop"] = "max_steps"

    context = _context(evidence)
    if abstain and not sufficient:
        text = REFUSAL
    else:
        text = generate(question, context)
    return {
        "answer": text,
        "pages": list(dict.fromkeys(item["slug"] for item in evidence.values())),
        "steps": len(trace),                        # = số lời gọi judge
        "sufficient": sufficient,
        "trace": trace,
        "context_tokens": llm.approx_tokens(context),
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Can I use the 3D view together with map mode?"
    out = answer(q)
    for i, t in enumerate(out["trace"], 1):
        print(f"step {i}: sufficient={t['sufficient']} -> {t['action']}({t['arg']})  "
              f"+{len(t['added'])} new  stop={t['stop'] or '-'}  missing: {t['missing'][:80]}")
    print("\n" + out["answer"])
    print("\npages:", ", ".join(out["pages"]))
    print(json.dumps({k: out[k] for k in ("steps", "sufficient", "context_tokens")}))