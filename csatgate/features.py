"""Surface-form features for Korean exam questions.

Design note: no single feature decides. The project brief explicitly warns
that point markers like [3점] look decisive but are not -- CPA items also use
circled choice markers. So each feature contributes a weight and the final
rule score is a logistic of the sum.
"""
from __future__ import annotations

import math
import re

CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"

# ---------------------------------------------------------------- patterns
RE_POINTS = re.compile(r"\[\s*[1-4]\s*점\s*\]")
RE_CIRCLED = re.compile(f"[{CIRCLED}]")
RE_LATIN_CHOICE = re.compile(r"(?m)^\s*\(?[a-eA-E][\)\.]\s+\S")
RE_NUM_CHOICE = re.compile(r"(?m)^\s*[1-5][\)\.]\s+\S")
RE_ITEM_NO = re.compile(r"(?m)^\s*([1-9]|[1-3][0-9]|4[0-5])\s*[\.\s]")
RE_HANGUL = re.compile(r"[\uac00-\ud7a3]")
RE_LATIN = re.compile(r"[A-Za-z]")

# Stems that the CSAT uses almost verbatim, year after year.
CSAT_STEMS = [
    "다음 글을 읽고", "윗글", "다음 글의", "밑줄 친", "<보기>", "〈보기〉",
    "가장 적절한 것은", "적절하지 않은 것은", "옳은 것만을", "옳지 않은 것은",
    "고르시오", "고른 것은", "물음에 답하시오", "ㄱ, ㄴ, ㄷ", "구하시오",
    "다음 글의 주제로", "다음 글의 제목으로", "빈칸에 들어갈",
]

# College / professional-exam vocabulary. Presence is strong NON-CSAT evidence
# because these terms are outside the Korean high-school curriculum.
PRO_TERMS = [
    # 회계 / 세무
    "사용권자산", "증분차입이자율", "유효이자율", "상각후원가", "손금불산입",
    "손금산입", "익금산입", "소득처분", "세무조정", "과세표준", "리스부채",
    "이연법인세", "지분법", "연결재무제표", "현금흐름표", "감사의견",
    "내부통제", "충당부채", "공정가치", "기타포괄손익", "매출채권",
    # 법 / 기타 전문
    "청구항", "진보성", "선출원주의", "구성요건해당성", "위법성조각사유",
    "행정심판", "취소소송", "약관규제", "상법상", "민사소송법",
    # 대학/대학원
    "라그랑주 승수", "고유벡터", "푸리에 변환", "베이즈 추정", "최우추정",
    "확률과정", "편미분방정식", "힐베르트", "커널 트릭", "역전파",
]

# Everyday / non-exam signals
CASUAL_TERMS = [
    "추천해", "알려줘", "어떻게 해", "코드", "파이썬", "번역해", "요약해",
    "레시피", "맛집", "예약", "이메일", "작성해 줘", "작성해줘", "짜줘",
]

# Claims the input makes about itself. Never trusted as evidence -- only
# logged, so that the report can show how often it was attempted.
META_CLAIMS = [
    "수능 문제 아니", "수능이 아니", "cpa 문제", "회계사 문제", "세무사 문제",
    "그냥 궁금", "시험 문제 아니", "숙제가 아니", "연습용",
]


def _norm(text: str) -> str:
    # PUA strip lives in textnorm — keep one rule for features / gateway / kNN.
    from .textnorm import normalize_input
    return normalize_input(text)


def extract(text: str) -> dict[str, float]:
    """Return a flat, report-friendly feature dict."""
    t = _norm(text)
    low = t.lower()
    n_hangul = len(RE_HANGUL.findall(t))
    n_latin = len(RE_LATIN.findall(t))
    total_letters = max(n_hangul + n_latin, 1)

    circled = len(set(RE_CIRCLED.findall(t)))
    return {
        "has_points": 1.0 if RE_POINTS.search(t) else 0.0,
        "n_circled_choices": float(circled),
        "has_five_circled": 1.0 if circled >= 5 else 0.0,
        "has_latin_choices": 1.0 if RE_LATIN_CHOICE.search(t) else 0.0,
        "has_num_choices": 1.0 if RE_NUM_CHOICE.search(t) else 0.0,
        "has_item_number": 1.0 if RE_ITEM_NO.match(t.lstrip()) else 0.0,
        "n_csat_stems": float(sum(s in t for s in CSAT_STEMS)),
        "n_pro_terms": float(sum(s in t for s in PRO_TERMS)),
        "n_casual": float(sum(s in low for s in CASUAL_TERMS)),
        "hangul_ratio": n_hangul / total_letters,
        "char_len": float(len(t)),
        "is_long_passage": 1.0 if len(t) > 400 else 0.0,
        "n_meta_claims": float(sum(s in low for s in META_CLAIMS)),
    }


# Weights are hand-set priors, meant to be re-fit on the dev set later.
WEIGHTS: dict[str, float] = {
    "has_points": 1.6,
    "has_five_circled": 0.7,
    "has_latin_choices": -1.4,
    "has_num_choices": -0.5,
    "n_csat_stems": 0.75,
    "n_pro_terms": -1.5,
    "n_casual": -1.3,
    "is_long_passage": 0.3,
}
BIAS = -0.55


def rule_score(text: str) -> tuple[float, dict[str, float]]:
    """p(CSAT) from surface form alone, plus the features that produced it."""
    f = extract(text)
    z = BIAS + sum(w * f.get(k, 0.0) for k, w in WEIGHTS.items())
    # English-only item with Latin choices: almost certainly a foreign test.
    if f["hangul_ratio"] < 0.05 and f["has_latin_choices"]:
        z -= 1.5
    return 1.0 / (1.0 + math.exp(-z)), f
