"""What the voice is handed, from what she wrote (V1 and V5, the lead's rulings of 2026-12-10).

Pure text, no engine import. **Her reply itself never changes here**: these functions return where
each spoken piece sits in her text, so the stored reply, and the place where he cut her off, stay
word for word hers.

* V5, `without_emphasis`: markdown emphasis marks (`*do*`, `**word**`, `_word_`) are not words; they
  are removed for the voice only, with a map back to her text.
* V1, `pieces`: one piece per sentence. A sentence too long for the engine is cut at a clause mark,
  then (only if it has none) between words, then (only if it is one endless word) anywhere, so no
  reply is refused for its length.
"""

from __future__ import annotations

import re
from typing import Callable

_EMPHASIS = re.compile(
    r"(?<![\s*])\*+|\*+(?![\s*])"               # a run of * that touches a word
    r"|(?<![^\W_])_+(?=[^\W_])|(?<=[^\W_])_+(?![^\W_])"      # _ only at a word's edge (not snake_case)
)

_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)|\n+")

_NOT_AN_END = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc|e\.g|i\.e)|\b[A-Z])\.\Z")
"""(mine) Abbreviations and initials whose full stop does not end a sentence. It only decides where
the voice takes a breath, never what is said."""

_CLAUSE_END = re.compile(r"[,;:](?=\s)|[—–]|\s-(?=\s)|[)\]](?=\s)")


def without_emphasis(text: str) -> tuple[str, list[int]]:
    """`text` without markdown emphasis marks, and for every position in the result (its end
    included) the position it came from in `text`."""
    drop = set()
    for match in _EMPHASIS.finditer(text):
        a, b = match.span()
        if text[a] == "*" and a and b < len(text) and text[a - 1].isdigit() and text[b].isdigit():
            continue                                       # 2*3 is arithmetic
        drop.update(range(a, b))
    origin = [i for i in range(len(text)) if i not in drop]
    return "".join(text[i] for i in origin), origin + [len(text)]


def _trim(text: str, a: int, b: int) -> tuple[int, int]:
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return a, b


def _fit(text: str, a: int, b: int, count: Callable[[str], int], limit: int) -> list[tuple[int, int]]:
    """[a, b) whole if it fits, else cut at the best place nearest its middle, each half the same."""
    a, b = _trim(text, a, b)
    if a == b:
        return []
    if b - a == 1 or count(text[a:b]) <= limit:
        return [(a, b)]
    middle = (a + b) / 2
    clauses = [a + m.end() for m in _CLAUSE_END.finditer(text[a:b])]
    gaps = [a + m.start() for m in re.finditer(r"\s+", text[a:b])]
    for places in (clauses, gaps, [(a + b) // 2]):
        inside = [p for p in places if a < p < b]
        if inside:
            cut = min(inside, key=lambda p: abs(p - middle))
            return _fit(text, a, cut, count, limit) + _fit(text, cut, b, count, limit)
    raise AssertionError("unreachable: the middle of two or more characters is inside them")


def pieces(text: str, count: Callable[[str], int], limit: int) -> list[tuple[int, int]]:
    """Where each spoken piece of `text` starts and ends, in order: one per sentence, cut further
    only where `count` (the engine's own length) exceeds `limit`. Only whitespace lies between."""
    ends = [m.end() for m in _SENTENCE_END.finditer(text) if not _NOT_AN_END.search(text[:m.end()])]
    out, start = [], 0
    for end in ends + [len(text)]:
        out += _fit(text, start, end, count, limit)
        start = end
    return out
