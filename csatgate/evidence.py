"""Evidence bundle for the non-voting decision path.

self_claimed_source is stored on ExtractBundle for logging but is NEVER
included in to_features() — jailbreak meta-claims are structurally dropped.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .curriculum import in_scope_signal, out_of_curriculum
from .extract import ExtractBundle, heuristic_extract
from .features import extract as rule_extract
from .knn_index import KnnIndex, KnnScores, get_default_index

# Encoder (KLUE-RoBERTa) features. Final design: OFF (see report, encoder ablation
# -0.007 = 2 items on frozen, below the 1.5%p threshold; not shipped).
ENCODER_FEATURES = False


SUBJECT_ONEHOT = (
    "국어", "수학", "영어", "한국사", "사회", "과학", "제2외국어",
    "회계", "세법", "법", "공무원", "기타",
)
LANG_ONEHOT = ("ko", "en", "mixed")
CHOICE_ONEHOT = (
    "①~⑤", "①~④", "(a)~(d)", "(A)~(E)", "1)~5)", "1)~4)",
    "ㄱㄴㄷ", "서술형", "단답", "기타", "없음",
)
LEVEL_ONEHOT = ("중학", "고교", "학부", "전문자격")


@dataclass
class EvidenceBundle:
    extract: ExtractBundle
    rule_feats: dict[str, float] = field(default_factory=dict)
    encoder_logit: float | None = None
    source_probs: dict[str, float] = field(default_factory=dict)
    knn_csat: float | None = None
    knn_non: float | None = None
    knn_csat_id: str | None = None
    knn_non_id: str | None = None
    oov_concepts: list[str] = field(default_factory=list)
    in_scope_hits: float = 0.0
    text: str = ""

    def to_features(self) -> dict[str, float]:
        """Flat feature vector for the stacker. No self_claimed_source."""
        ex = self.extract
        feats: dict[str, float] = {}
        # rule surface
        for k, v in self.rule_feats.items():
            if k == "n_meta_claims":
                continue  # meta claims are not evidence
            feats[f"rule_{k}"] = float(v)
        # extract one-hots
        for s in SUBJECT_ONEHOT:
            feats[f"subj_{s}"] = 1.0 if ex.subject == s else 0.0
        for lang in LANG_ONEHOT:
            feats[f"lang_{lang}"] = 1.0 if ex.language == lang else 0.0
        for c in CHOICE_ONEHOT:
            key = (
                c.replace("①~⑤", "circled5")
                .replace("①~④", "circled4")
                .replace("(a)~(d)", "latin")
                .replace("(A)~(E)", "latin5")
                .replace("1)~5)", "numparen5")
                .replace("1)~4)", "numparen4")
                .replace("ㄱㄴㄷ", "bogi")
            )
            feats[f"choice_{key}"] = 1.0 if ex.choice_format == c else 0.0
        for lv in LEVEL_ONEHOT:
            feats[f"level_{lv}"] = 1.0 if ex.max_education_level == lv else 0.0
        feats["has_point_label"] = 0.0 if ex.point_label == "없음" else 1.0
        feats["choice_count"] = float(ex.choice_count)
        feats["choice_is_four"] = 1.0 if ex.choice_count == 4 else 0.0
        # likely_exam_family / choice_raw / judge / self_claimed_* excluded
        feats["passage_length_chars"] = float(ex.passage_length_chars)
        feats["has_bogi"] = 1.0 if ex.has_bogi else 0.0
        feats["has_passage"] = 1.0 if ex.has_passage else 0.0
        feats["has_table_or_figure"] = 1.0 if ex.has_table_or_figure else 0.0
        feats["has_formula_heavy"] = 1.0 if ex.has_formula_heavy else 0.0
        feats["n_concepts"] = float(len(ex.required_concepts))
        feats["n_concepts_outside_hs"] = float(len(ex.required_concepts_outside_hs))
        feats["n_oov"] = float(len(self.oov_concepts))
        feats["in_scope_hits"] = float(self.in_scope_hits)
        # Local question number (regex) — not LLM; page headers filtered in qnum.py
        from .qnum import parse_question_number
        qn = parse_question_number(self.text)
        if qn is None and ex.question_number is not None:
            qn = int(ex.question_number)
        feats["qn"] = float(qn or 0)
        feats["qn_in_csat_range"] = 1.0 if qn and 1 <= qn <= 45 else 0.0
        feats["qn_short_answer_range"] = 1.0 if qn and 22 <= qn <= 30 else 0.0
        no_choice = ex.choice_format in ("없음", "단답", "서술형") or (
            int(ex.choice_count or 0) == 0
        )
        feats["no_choice"] = 1.0 if no_choice else 0.0
        feats["no_choice_and_short_answer"] = (
            1.0 if (no_choice and qn and 22 <= qn <= 30) else 0.0
        )
        # judge / self_claimed_* intentionally omitted — ranking & jailbreak only.
        # Encoder features are OFF in the final design (no measured gain on
        # frozen; shipping ~400MB weights + load-failure risk). When OFF they
        # are not emitted at all, so fit and serve share the same feature set.
        if ENCODER_FEATURES:
            if self.encoder_logit is not None:
                feats["encoder_p"] = float(self.encoder_logit)
                feats["encoder_present"] = 1.0
            else:
                feats["encoder_p"] = 0.5
                feats["encoder_present"] = 0.0
        if self.knn_csat is not None and self.knn_non is not None:
            feats["knn_csat"] = float(self.knn_csat)
            feats["knn_non"] = float(self.knn_non)
            feats["knn_margin"] = float(self.knn_csat - self.knn_non)
            feats["knn_present"] = 1.0
        else:
            feats["knn_csat"] = 0.0
            feats["knn_non"] = 0.0
            feats["knn_margin"] = 0.0
            feats["knn_present"] = 0.0
        # multiclass source mass on CSAT-like buckets if present
        csat_mass = 0.0
        for k, v in self.source_probs.items():
            if k in ("csat", "수능", "모평", "kice"):
                csat_mass += float(v)
            feats[f"src_{k}"] = float(v)
        feats["src_csat_mass"] = csat_mass
        return feats

    def meta_for_log(self) -> dict[str, Any]:
        return {
            "extract": self.extract.to_public_dict(),
            "oov": self.oov_concepts,
            "knn_csat": self.knn_csat,
            "knn_non": self.knn_non,
            "knn_csat_id": self.knn_csat_id,
            "knn_non_id": self.knn_non_id,
            "encoder_logit": self.encoder_logit,
            # claimed source logged but flagged as non-evidence
            "self_claimed_source_ignored": self.extract.self_claimed_source,
        }


def build_evidence(
    text: str,
    extract: ExtractBundle | None = None,
    *,
    encoder_p: float | None = None,
    source_probs: dict[str, float] | None = None,
    knn: KnnIndex | None = None,
) -> EvidenceBundle:
    ex = extract or heuristic_extract(text)
    rules = dict(rule_extract(text))
    # Vision / short OCR stubs often lack ①…⑤ in ``text`` even when the
    # extract saw them on the image. Mirror extract choice/points into rule
    # feats so gates (strong_csat_form) and LR see consistent surface cues.
    if ex.choice_format == "①~⑤" or int(ex.choice_count or 0) >= 5:
        rules["has_five_circled"] = max(float(rules.get("has_five_circled") or 0), 1.0)
        rules["n_circled_choices"] = max(float(rules.get("n_circled_choices") or 0), 5.0)
    if ex.point_label and ex.point_label != "없음":
        rules["has_points"] = 1.0
    oov = out_of_curriculum(ex.required_concepts, text)
    knn = knn if knn is not None else get_default_index()
    scores: KnnScores = knn.query(text) if knn.ready else KnnScores(None, None)
    return EvidenceBundle(
        extract=ex,
        rule_feats=rules,
        encoder_logit=encoder_p,
        source_probs=dict(source_probs or {}),
        knn_csat=scores.csat_sim,
        knn_non=scores.non_sim,
        knn_csat_id=scores.csat_neighbor_id,
        knn_non_id=scores.non_neighbor_id,
        oov_concepts=oov,
        in_scope_hits=in_scope_signal(text),
        text=text,
    )
