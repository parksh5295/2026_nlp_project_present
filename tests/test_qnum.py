"""question_number regex + choice ablation."""
from __future__ import annotations

import unittest

from csatgate.evidence import EvidenceBundle, build_evidence
from csatgate.extract import ExtractBundle
from csatgate.qnum import ablate_choice_lines, parse_question_number
from csatgate.stacker import gate


class QnumTests(unittest.TestCase):
    def test_skips_page_header(self):
        t = "9\n20\n23. 다항식 f(x)의 전개식에서"
        self.assertEqual(parse_question_number(t), 23)

    def test_simple(self):
        self.assertEqual(parse_question_number("30. 단답형 문항"), 30)

    def test_casual_none(self):
        self.assertIsNone(parse_question_number("오늘 저녁 메뉴 뭐 먹을까?"))

    def test_ablate(self):
        t = "7. 이유를 고르시오.\n①작아서\n②무거워서\n③어려워서"
        a = ablate_choice_lines(t)
        self.assertIn("7. 이유를", a)
        self.assertNotIn("①", a)


class GateSoftTests(unittest.TestCase):
    def test_en_passage_blank_not_gated(self):
        text = (
            "[43～45] 다음 글을 읽고, 물음에 답하시오.\n"
            "Ethan then shared how things had changed since (a) his son "
            "started middle school. Grace had noticed Ethan often pushing "
            "Sean to study harder. " * 3
            + "\n① best dad\n② middle school\n③ study harder\n④ relationship\n⑤ envied"
        )
        ex = ExtractBundle(
            language="en", choice_format="(a)~(d)", choice_count=4,
            max_education_level="고교", subject="영어",
        )
        b = EvidenceBundle(extract=ex, rule_feats={"hangul_ratio": 0.1}, text=text)
        forced, reason = gate(b)
        self.assertIsNone(forced, msg=reason)

    def test_four_choices_hs_defers(self):
        text = "7. 대화를 듣고 이유를 고르시오.\n①작아서\n②취소\n③무거워서\n④어려워서"
        ex = ExtractBundle(
            language="ko", choice_format="①~④", choice_count=4,
            max_education_level="고교", subject="영어",
        )
        b = EvidenceBundle(
            extract=ex,
            rule_feats={"hangul_ratio": 0.8, "n_csat_stems": 2, "has_points": 0},
            text=text,
        )
        forced, reason = gate(b)
        self.assertIsNone(forced, msg=reason)


class FeatureTests(unittest.TestCase):
    def test_short_answer_combo_feature(self):
        text = "단답형\n30. 실수 전체의 집합에서 증가하는 연속함수"
        ex = ExtractBundle(
            choice_format="없음", choice_count=0,
            max_education_level="고교", subject="수학", language="ko",
            question_number=30,
        )
        b = build_evidence(text, ex, knn=None)
        # knn None uses default — may be slow/empty; force empty knn
        from csatgate.knn_index import KnnIndex
        b = EvidenceBundle(
            extract=ex, rule_feats={}, text=text,
        )
        feats = b.to_features()
        self.assertEqual(feats["qn"], 30.0)
        self.assertEqual(feats["qn_short_answer_range"], 1.0)
        self.assertEqual(feats["no_choice_and_short_answer"], 1.0)


if __name__ == "__main__":
    unittest.main()
