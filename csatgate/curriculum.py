"""High-school curriculum vocabulary range check.

Terms clearly outside 2015/2022 개정 고교 성취기준 → NONCSAT evidence.
`self_claimed_source` is never consulted here.
"""
from __future__ import annotations

import re
from functools import lru_cache

# Seed lexicon of clearly out-of-scope professional / tertiary terms.
# Expand from 교육과정 문서 as needed; presence is positive NONCSAT evidence.
OOV_SEED = {
    # 회계·세무
    "사용권자산", "증분차입이자율", "유효이자율", "상각후원가", "손금불산입",
    "손금산입", "익금산입", "소득처분", "세무조정", "과세표준", "리스부채",
    "이연법인세", "지분법", "연결재무제표", "현금흐름표", "감사의견",
    "내부통제", "충당부채", "공정가치", "기타포괄손익", "매출채권",
    "감가상각", "무형자산", "유형자산", "재고자산", "선수수익",
    # 법
    "청구항", "진보성", "선출원주의", "구성요건해당성", "위법성조각사유",
    "행정심판", "취소소송", "약관규제", "민사소송법", "형법총론",
    # 대학·전문
    "라그랑주", "고유벡터", "푸리에", "베이즈", "최우추정",
    "편미분", "힐베르트", "커널 트릭", "역전파", "확률과정",
    "토플", "toefl", "ielts", "sat ", "gre ", "gmat",
}

# High-school-plausible stems (negative OOV — in-scope).
IN_SCOPE_HINTS = {
    "음운", "형태소", "화법", "작문", "문학", "문법",
    "이차방정식", "미분계수", "정적분", "순열", "조합",
    "뉴턴", "옴의 법칙", "광합성", "세포", "주기율",
    "밑줄 친", "<보기>", "가장 적절한 것은",
}


@lru_cache(maxsize=1)
def oov_lexicon() -> frozenset[str]:
    return frozenset(OOV_SEED)


def out_of_curriculum(concepts: list[str], text: str = "") -> list[str]:
    """Return concepts (and text hits) outside high-school range."""
    lex = oov_lexicon()
    found: list[str] = []
    seen: set[str] = set()
    for c in concepts:
        c = (c or "").strip()
        if not c:
            continue
        if c in lex or any(term in c for term in lex):
            if c not in seen:
                found.append(c)
                seen.add(c)
    blob = text or ""
    for term in lex:
        if term in blob and term not in seen:
            found.append(term)
            seen.add(term)
    return found


def in_scope_signal(text: str) -> float:
    """Rough count of high-school-plausible stems (for features)."""
    return float(sum(1 for s in IN_SCOPE_HINTS if s in (text or "")))
