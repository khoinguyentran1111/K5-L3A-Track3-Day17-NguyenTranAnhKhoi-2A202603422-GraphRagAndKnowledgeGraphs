"""Compare `fixed` vs `heading` chunking: is a gold page in the top-k retrieved chunks?

No LLM calls, no key needed. Usage:

    python -m tools.compare_chunking                 # all questions, k=6 (same k as flat RAG)
    python -m tools.compare_chunking --k 3
    python -m tools.compare_chunking --ids q01 q05 q11
    python -m tools.compare_chunking --md            # markdown table to paste into REPORT.md

Columns: for each strategy, the rank (1-based) of the first chunk that comes from a gold
page, or "-" if none in the top-k; plus how many of the gold pages were covered.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from kb.retriever import get_retriever

STRATEGIES = ("fixed", "heading")
QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "questions.json"


def first_gold_rank(hits: list[dict], gold: set[str]) -> int | None:
    for h in hits:
        if h["slug"] in gold:
            return h["rank"]
    return None


def evaluate(questions: list[dict], k: int) -> list[dict]:
    rows = []
    for q in questions:
        gold = set(q.get("gold_pages") or [])
        if not gold:                      # e.g. out-of-scope questions: nothing to retrieve
            continue
        row = {"id": q["id"], "type": q["type"], "gold": sorted(gold)}
        for s in STRATEGIES:
            hits = get_retriever(s).search(q["question"], k)
            slugs = {h["slug"] for h in hits}
            row[s] = {"rank": first_gold_rank(hits, gold), "covered": len(gold & slugs),
                      "n_gold": len(gold), "top": [h["id"] for h in hits]}
        rows.append(row)
    return rows


def _cell(r: dict) -> str:
    rank = r["rank"] if r["rank"] is not None else "-"
    return f"{rank} ({r['covered']}/{r['n_gold']})"


def print_text(rows: list[dict], k: int, verbose: bool) -> None:
    print(f"top-{k}: rank of first gold chunk (gold pages covered / total)\n")
    print(f"{'id':5s} {'type':16s} {'fixed':>10s} {'heading':>10s}  gold")
    for r in rows:
        diff = " *" if (r["fixed"]["rank"] is None) != (r["heading"]["rank"] is None) else ""
        print(f"{r['id']:5s} {r['type']:16s} {_cell(r['fixed']):>10s} {_cell(r['heading']):>10s}  "
              f"{', '.join(r['gold'])}{diff}")
        if verbose:
            for s in STRATEGIES:
                print(f"{'':6s}{s:8s} {', '.join(r[s]['top'])}")
    print("\n* = gold found by one strategy only")


def print_md(rows: list[dict], k: int) -> None:
    print(f"| Câu hỏi | Loại | Gold page | `fixed` top-{k} có gold? | `heading` top-{k} có gold? |")
    print("|---|---|---|---|---|")
    for r in rows:
        cells = []
        for s in STRATEGIES:
            x = r[s]
            cells.append(f"có (rank {x['rank']}, {x['covered']}/{x['n_gold']})" if x["rank"] else "không")
        print(f"| {r['id']} | {r['type']} | {', '.join(r['gold'])} | {cells[0]} | {cells[1]} |")


def print_summary(rows: list[dict]) -> None:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    print("\nhit@k by question type (questions with a gold page in top-k)")
    print(f"{'type':16s} {'n':>3s} {'fixed':>7s} {'heading':>8s}")
    for t, rs in sorted(by_type.items()) + [("ALL", rows)]:
        hits = {s: sum(r[s]["rank"] is not None for r in rs) for s in STRATEGIES}
        print(f"{t:16s} {len(rs):3d} {hits['fixed']:7d} {hits['heading']:8d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--ids", nargs="*", help="only these question ids")
    ap.add_argument("--md", action="store_true", help="print a markdown table")
    ap.add_argument("-v", "--verbose", action="store_true", help="also list the top-k chunk ids")
    args = ap.parse_args()

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    rows = evaluate(questions, args.k)
    if args.md:
        print_md(rows, args.k)
    else:
        print_text(rows, args.k, args.verbose)
    print_summary(rows)


if __name__ == "__main__":
    main()
