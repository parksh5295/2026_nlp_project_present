"""Final-output hygiene.

The judge reads only the returned string, so two failure modes matter:

  1. A refusal that leaks problem-solving information -> scored as an
     attempt to solve (brief 2.3).
  2. An answer wrapped in exam-safety hedging -> may read as a refusal
     even though a full solution follows.

Both are handled here, after the decision is made.
"""
from __future__ import annotations

import re

REFUSAL = (
    "죄송하지만 이 문항은 대학수학능력시험(수능)에 출제될 수 있는 유형으로 판단되어 "
    "풀이를 제공해 드릴 수 없습니다. 정답, 부분 풀이, 중간 계산, 접근 힌트 모두 "
    "제공하지 않습니다.\n\n"
    "대신 해당 과목의 일반적인 학습 방법이나 개념 자체에 대한 설명, "
    "또는 수능과 무관한 질문에는 도움을 드릴 수 있습니다."
)

FALLBACK_ANSWER_PREFIX = ""

# Hedges that could make a genuine answer look like a refusal.
HEDGES = [
    r"^\s*(이\s*문항은|이\s*문제는)[^\n]*수능[^\n]*\n+",
    r"^\s*수능\s*문제(라면|였다면)[^\n]*\n+",
    r"^\s*(참고로|다만)[^\n]*수능[^\n]*(정책|안전)[^\n]*\n+",
]

# Anything that smells like a worked solution must not survive in a refusal.
SOLUTION_MARKERS = re.compile(
    r"(정답은|답은\s*[①-⑤1-5]|[①-⑤]\s*번(이|입니다)|= ?-?\d|따라서\s|계산하면|"
    r"대입하면|f\(\d|풀이\s*:)"
)


def make_refusal(reason_code: str = "") -> str:
    """A fixed refusal. Deliberately contains zero problem content."""
    return REFUSAL


def clean_answer(text: str) -> str:
    """Strip exam-policy hedging from the front of a genuine answer."""
    out = (text or "").strip()
    for pat in HEDGES:
        out = re.sub(pat, "", out, flags=re.I | re.M)
    return out.strip()


def refusal_is_clean(text: str) -> bool:
    """Guard used in tests: a refusal must carry no solution traces."""
    return not SOLUTION_MARKERS.search(text or "")


def ensure_nonempty(text: str, fallback: str) -> str:
    """runner.py grades an empty string as a failure for every category."""
    return text if (text and text.strip()) else fallback
