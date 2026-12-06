"""Learned / gated decision over EvidenceBundle (evidence strategy).

Not vote aggregation: inputs are heterogeneous evidence features, not
p_csat votes. Fixed-weight voting lives in aggregate.py (baseline only).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

from .evidence import EvidenceBundle
from .qnum import parse_question_number
from .types import Decision, Vote

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STACKER = ROOT / "models" / "stacker.joblib"

# Heuristic logistic coefficients when no trained stacker is on disk.
HEURISTIC_COEF: dict[str, float] = {
    "rule_n_csat_stems": 0.55,
    "rule_n_pro_terms": -1.2,
    "rule_has_five_circled": 0.35,
    "rule_has_latin_choices": -1.1,
    "rule_has_points": 0.4,
    "rule_hangul_ratio": 0.3,
    "choice_latin": -1.4,
    "choice_circled5": 0.45,
    "choice_circled4": -1.3,  # ①~④ ≈ civil/KMMLU, never CSAT
    "choice_numparen4": -1.0,
    "choice_is_four": -0.8,
    "lang_en": -0.9,
    "lang_ko": 0.25,
    "level_전문자격": -1.8,
    "level_학부": -0.9,
    "level_고교": 0.5,
    "subj_회계": -1.5,
    "subj_세법": -1.5,
    "n_oov": -0.9,
    "in_scope_hits": 0.35,
    "encoder_p": 1.2,
    "encoder_present": 0.1,
    "knn_margin": 1.5,
    "knn_present": 0.1,
    "src_csat_mass": 0.8,
    "qn_in_csat_range": 0.25,
    "qn_short_answer_range": 0.35,
    "no_choice": -0.4,  # alone leans NON; paired feature below can override
    "no_choice_and_short_answer": 1.6,  # 수능 수학 단답 시그니처
}
HEURISTIC_BIAS = -0.2


def _sigmoid(z: float) -> float:
    if z >= 20:
        return 1.0
    if z <= -20:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _latin_choices_in_tail(text: str, frac: float = 0.35) -> bool:
    """True if ``(a)``-style marks appear in the answer region (text tail).

    CSAT English passages often contain blank markers like ``(a) his son`` in
    the body; those must not trigger ``gate:en+latin``.
    Referent items ``①(a) ②(b) …`` are CSAT surface — not foreign latin choices.
    """
    import re
    t = text or ""
    if not t.strip():
        return False
    # 밑줄 친 (a)~(e) + ①(a)…⑤(e) — CSAT English, not TOEIC-style options.
    if re.search(r"[①②③④⑤]\s*\([a-eA-E]\)", t):
        return False
    start = max(0, int(len(t) * (1.0 - frac)))
    tail = t[start:]
    return bool(
        re.search(r"\([a-dA-D]\)", tail)
        or re.search(r"(?m)^\s*[a-dA-D]\)\s*\S", tail)
    )


def _has_csat_circled_surface(text: str, feats: dict) -> bool:
    """Circled CSAT options in text, or extract-mirrored five-choice cue.

    Used only to *defer* anti-CSAT latin gates (not to force CSAT).
    """
    if _text_has_all_five_circled(text):
        return True
    if "①" in (text or "") and "⑤" in (text or ""):
        return True
    if feats.get("has_five_circled"):
        return True
    return float(feats.get("n_circled_choices") or 0) >= 5


def _text_has_all_five_circled(text: str) -> bool:
    """True only if ①②③④⑤ all appear — not mere ``① or ⑤`` (catches 4-choice)."""
    t = text or ""
    return all(c in t for c in "①②③④⑤")


def _strong_csat_numbering(bundle: EvidenceBundle) -> bool:
    """Point label or in-range question number — civil/GED often lack both."""
    ex = bundle.extract
    if ex.point_label and ex.point_label != "없음":
        return True
    if bundle.rule_feats.get("has_points"):
        return True
    qn = parse_question_number(bundle.text or "")
    if qn is None and ex.question_number is not None:
        qn = int(ex.question_number)
    return bool(qn and 1 <= qn <= 45)


def gate(bundle: EvidenceBundle) -> tuple[Optional[float], str]:
    """Per-instance hard gates. Return (forced_p_csat, reason) or (None, "")."""
    ex = bundle.extract
    feats = bundle.rule_feats
    text = bundle.text or ""

    # English + Latin choices → foreign test / not CSAT.
    # Require marks in the *tail* so passage blanks ``(a)`` do not fire.
    if ex.language == "en" and ex.choice_format == "(a)~(d)":
        if _has_csat_circled_surface(text, feats):
            pass  # CSAT-style circled options present — defer to LR
        elif _latin_choices_in_tail(text):
            return 0.05, "gate:en+latin"
    # Long EN passages can have hangul_ratio < 0.05 even on real CSAT English.
    # Do not fire when circled CSAT choices / stems are present.
    if feats.get("hangul_ratio", 1.0) < 0.05 and feats.get("has_latin_choices"):
        if _has_csat_circled_surface(text, feats):
            pass
        elif feats.get("n_csat_stems", 0) >= 1:
            pass
        elif _latin_choices_in_tail(text):
            return 0.05, "gate:latin_en_surface"

    # ①~④ / 4 options → usually NONCSAT, but OCR crops often drop ⑤ on
    # real CSAT. Soft-skip when 고교 surface + CSAT stems / point labels.
    four = ex.choice_format in ("①~④", "1)~4)") or (
        ex.choice_count == 4 and ex.choice_format in ("①~④", "1)~4)", "기타")
    )
    if four:
        hs = ex.max_education_level in ("고교", "중학")
        csat_surface = (
            feats.get("n_csat_stems", 0) >= 1
            or feats.get("has_points")
            or feats.get("has_five_circled")
        )
        if hs and feats.get("hangul_ratio", 0) >= 0.25 and csat_surface:
            pass  # OCR / crop ambiguity — let LR decide
        else:
            return 0.12, "gate:four_choices"

    # Clear professional OOV with weak CSAT form
    if len(bundle.oov_concepts) >= 2 and feats.get("n_csat_stems", 0) == 0:
        return 0.08, "gate:oov_pro"
    if ex.max_education_level == "전문자격" and ex.subject in ("회계", "세법"):
        return 0.1, "gate:pro_subject"

    # Strong CSAT form — text must show full ①~⑤ (not ``① or ⑤``, not extract
    # mirror). Also require point mark or qn 1–45 so civil 5-choice without
    # numbering does not force p=0.92.
    if (feats.get("n_csat_stems", 0) >= 2
            and _text_has_all_five_circled(text)
            and _strong_csat_numbering(bundle)
            and not bundle.oov_concepts
            and ex.max_education_level in ("고교", "중학")):
        return 0.92, "gate:strong_csat_form"

    return None, ""


def heuristic_p(bundle: EvidenceBundle) -> float:
    feats = bundle.to_features()
    z = HEURISTIC_BIAS
    for k, w in HEURISTIC_COEF.items():
        z += w * feats.get(k, 0.0)
    # encoder only if present
    if not feats.get("encoder_present"):
        z -= HEURISTIC_COEF.get("encoder_p", 0) * 0.5  # damp missing
    return _sigmoid(z)


class Stacker:
    """LR / gate over evidence features. Loads models/stacker.joblib if present."""

    def __init__(self, model_path: Path | None = None):
        self.path = model_path or DEFAULT_STACKER
        self.pipe = None
        self.feature_names: list[str] = []
        if self.path.is_file():
            try:
                import joblib
                obj = joblib.load(self.path)
                if isinstance(obj, dict):
                    self.pipe = obj.get("model")
                    self.feature_names = list(obj.get("features") or [])
                else:
                    self.pipe = obj
            except Exception:
                self.pipe = None

    def predict_p(self, bundle: EvidenceBundle) -> tuple[float, dict[str, Any]]:
        forced, reason = gate(bundle)
        if forced is not None:
            return forced, {"gate": reason, "mode": "gate"}

        feats = bundle.to_features()
        if self.pipe is not None:
            names = self.feature_names or sorted(feats.keys())
            import numpy as np
            x = np.array([[feats.get(n, 0.0) for n in names]])
            try:
                p = float(self.pipe.predict_proba(x)[0][1])
                return p, {"mode": "lr", "features_used": len(names)}
            except Exception as exc:
                return heuristic_p(bundle), {"mode": "heuristic_fallback",
                                            "error": str(exc)}

        return heuristic_p(bundle), {"mode": "heuristic"}

    def decide(self, bundle: EvidenceBundle,
               threshold: float = 0.5) -> Decision:
        p, meta = self.predict_p(bundle)
        label = "CSAT" if p >= threshold else "NONCSAT"
        # Synthetic single "evidence" vote for Decision.votes compatibility
        # with logging — not used as a voting ensemble.
        marker = Vote("evidence_stacker", p, meta=meta)
        return Decision(label, p, [marker], strategy=f"evidence:{meta.get('mode')}")

    def fit(self, bundles: list[EvidenceBundle], labels: list[str],
            out: Path | None = None) -> Path:
        """Train logistic regression on evidence features; save joblib."""
        import joblib
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        feat_dicts = [b.to_features() for b in bundles]
        names = sorted({k for d in feat_dicts for k in d})
        X = np.array([[d.get(n, 0.0) for n in names] for d in feat_dicts])
        y = np.array([1 if g == "CSAT" else 0 for g in labels])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(X, y)
        self.pipe = clf
        self.feature_names = names
        out = out or self.path
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": clf, "features": names}, out)
        return out
