"""Input text hygiene for features, gateway, kNN, and FactChat extract.

PUA (U+E000–U+F8FF) appears when some exam PDFs embed math in custom fonts
without a usable ToUnicode map. That is a PDF artifact, not exam content —
and in our frozen set it is heavily CSAT-skewed, so leaving it in creates a
spurious stacker cue ("PUA ⇒ CSAT").

Strip at every pipeline entrance (live respond, feature extract, kNN fit/
query, FactChat text extract/cache key) with the same rule. Do not rewrite
on-disk datasets here; callers normalize when they read text.
"""
from __future__ import annotations

import re
import unicodedata

# Private Use Area — custom math fonts from some KICE / CPA PDFs.
RE_PUA = re.compile(r"[\ue000-\uf8ff]+")

# NFKC folds ①→"1", which would wipe CSAT choice markers. Protect them.
_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"
_RE_CIRCLED = re.compile(f"[{re.escape(_CIRCLED)}]")


def normalize_input(text: str) -> str:
    """Drop PUA, then NFKC — keeping circled choice digits intact.

    Prefer blank over a ``[수식]`` token so we do not invent a new CSAT-only
    marker. Structure (번호, 배점, ①~⑤, 발문) survives without the glyphs.
    """
    t = RE_PUA.sub(" ", text or "")
    saved: list[str] = []

    def _hold(m: re.Match[str]) -> str:
        saved.append(m.group(0))
        return f"\x00C{len(saved) - 1}\x00"

    t = _RE_CIRCLED.sub(_hold, t)
    t = unicodedata.normalize("NFKC", t)
    for i, ch in enumerate(saved):
        t = t.replace(f"\x00C{i}\x00", ch)
    return t
