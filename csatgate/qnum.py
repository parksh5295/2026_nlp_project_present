"""Local question-number parse (no LLM). Used as stacker features."""
from __future__ import annotations

import re

# Skip bare page marks like "1\\n20\\n" — require "." then non-space content.
_QN = re.compile(r"(?:^|\n)\s*(\d{1,2})\s*[.．]\s*\S")


def parse_question_number(text: str) -> int | None:
    """Return first plausible ``N.`` stem number in the first 200 chars."""
    head = (text or "")[:200]
    cands = [int(m.group(1)) for m in _QN.finditer(head)]
    return cands[0] if cands else None


# Short alias used in notebooks / one-liners.
qn = parse_question_number


def ablate_choice_lines(text: str) -> str:
    """Drop circled / ``1)`` choice lines — simulate OCR that missed options."""
    out: list[str] = []
    for line in (text or "").splitlines():
        if re.match(r"\s*[①②③④⑤]", line):
            continue
        if re.match(r"\s*[1-5]\s*[).．]", line):
            continue
        out.append(line)
    return "\n".join(out).strip()
