"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """One chunk per section, text prefixed with its breadcrumb.

    Rules:
      * A heading line (`## Foo`) starts a new section. Lines inside ``` code fences are
        never headings (code comments often start with '#').
      * The breadcrumb is the page title followed by the *current* H2/H3/... path, e.g.
        "Combos > Arrangements > Lens". The H1 is the page title, do not repeat it.
      * Skip sections whose body (without the breadcrumb) is empty.
      * If a section is longer than `max_chars`, split it on blank lines into pieces of at
        most ~max_chars, each piece keeping the same breadcrumb.
      * Chunk text = breadcrumb + "\\n\\n" + body. Use _chunk() to build the dict.
    """
    title = page["title"].strip()
    out: list[dict] = []
    path: list[tuple[int, str]] = []   # stack of (level, heading text) below the H1
    buf: list[str] = []                 # body lines of the current section
    in_fence = False

    def breadcrumb() -> str:
        return " > ".join([title] + [h for _, h in path])

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        crumb = breadcrumb()
        for piece in _split_body(body, max_chars):
            out.append(_chunk(page, len(out), crumb, f"{crumb}\n\n{piece}"))

    for line in page["markdown"].splitlines():
        if _FENCE.match(line.lstrip()):
            in_fence = not in_fence
            buf.append(line)
            continue
        m = None if in_fence else _HEADING.match(line)
        if m is None:
            buf.append(line)
            continue
        flush()                                       # heading closes the previous section
        level = len(m.group(1))
        text = m.group(2).strip().rstrip("#").strip()  # "## Foo ##" -> "Foo"
        if level == 1:
            path.clear()                              # H1 = page title, never in the path
            continue
        while path and path[-1][0] >= level:          # pop siblings / deeper headings
            path.pop()
        path.append((level, text))
    flush()
    return out


def _blocks(body: str) -> list[str]:
    """Split on blank lines, but never inside a ``` code fence."""
    blocks, cur, in_fence = [], [], False
    for line in body.splitlines():
        if _FENCE.match(line.lstrip()):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if cur:
                blocks.append("\n".join(cur))
                cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def _split_body(body: str, max_chars: int) -> list[str]:
    """Greedily pack blank-line-separated blocks into pieces of at most ~max_chars.

    A single block longer than max_chars becomes its own piece (never cut mid-sentence
    or mid code fence).
    """
    if len(body) <= max_chars:
        return [body]
    pieces, cur = [], ""
    for block in _blocks(body):
        if cur and len(cur) + 2 + len(block) > max_chars:
            pieces.append(cur)
            cur = block
        else:
            cur = f"{cur}\n\n{block}" if cur else block
    if cur:
        pieces.append(cur)
    return pieces


def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])