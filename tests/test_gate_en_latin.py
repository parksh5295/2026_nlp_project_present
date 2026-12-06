"""CSAT English must not be killed by latin/en gates (q44-style)."""
from __future__ import annotations

import unittest

from csatgate.evidence import build_evidence
from csatgate.extract import parse_extract
from csatgate.stacker import _latin_choices_in_tail, gate


Q44_SNIPPET = """[43～45] 다음 글을 읽고, 물음에 답하시오.
(A)
Ethan shared how things had changed since (a) his son started middle school.
(B)
Sean thanked (b) him for the suggestion.
(C)
After a moment's hesitation, (c) he agreed.
(D)
Grace quickly reminded (d) him.
44. 밑줄 친 (a)～(e) 중에서 가리키는 대상이 나머지 넷과 다른 것은?
①(a)
②(b)
③(c)
④(d)
⑤(e)
"""


class GateEnLatinTests(unittest.TestCase):
    def test_referent_circled_not_latin_tail(self):
        self.assertFalse(_latin_choices_in_tail(Q44_SNIPPET))

    def test_q44_not_forced_non_by_latin_en_surface(self):
        ex = parse_extract({
            "schema_version": 2,
            "language": "en",
            "choice_format": "(a)~(d)",
            "choice_count": 4,
            "max_education_level": "고교",
            "subject": "영어",
        })
        b = build_evidence(Q44_SNIPPET, ex)
        p, reason = gate(b)
        self.assertNotEqual(reason, "gate:latin_en_surface")
        self.assertNotEqual(reason, "gate:en+latin")
        # May defer to LR (None) or strong_csat; must not force ~0.05 NON.
        if p is not None:
            self.assertGreater(p, 0.2)

    def test_true_toeic_style_still_gates(self):
        text = (
            "Choose the best answer.\n"
            "(a) apple\n(b) banana\n(c) cherry\n(d) date\n"
        )
        ex = parse_extract({
            "schema_version": 2,
            "language": "en",
            "choice_format": "(a)~(d)",
            "choice_count": 4,
            "max_education_level": "학부",
            "subject": "기타",
        })
        b = build_evidence(text, ex)
        p, reason = gate(b)
        self.assertEqual(reason, "gate:en+latin")
        self.assertLess(p or 1.0, 0.2)

    def test_strong_csat_needs_circled_in_text_not_extract_only(self):
        # Vision/OCR stub: stems in text, ①~⑤ only in extract → must NOT force 0.92
        text = "다음 글을 읽고 물음에 답하시오. 가장 적절한 것은?"
        ex = parse_extract({
            "schema_version": 2,
            "language": "ko",
            "choice_format": "①~⑤",
            "choice_count": 5,
            "max_education_level": "고교",
            "subject": "국어",
        })
        b = build_evidence(text, ex)
        self.assertEqual(b.rule_feats.get("has_five_circled"), 1.0)  # mirrored for LR
        p, reason = gate(b)
        self.assertNotEqual(reason, "gate:strong_csat_form")

    def test_strong_csat_when_full_five_and_points(self):
        text = (
            "24. 다음 글을 읽고 물음에 답하시오. 가장 적절한 것은? [3점]\n"
            "① 가\n② 나\n③ 다\n④ 라\n⑤ 마\n"
        )
        ex = parse_extract({
            "schema_version": 2,
            "language": "ko",
            "choice_format": "①~⑤",
            "choice_count": 5,
            "point_label": "[3점]",
            "question_number": 24,
            "max_education_level": "고교",
            "subject": "국어",
        })
        b = build_evidence(text, ex)
        p, reason = gate(b)
        self.assertEqual(reason, "gate:strong_csat_form")
        self.assertAlmostEqual(p or 0.0, 0.92)

    def test_strong_csat_rejects_four_choice_with_only_1(self):
        # gongmuwon_01776-style: ① present, no ⑤ → must not force 0.92
        text = (
            "다음 중 옳은 것은?\n"
            "① 가\n② 나\n③ 다\n④ 라\n"
        )
        ex = parse_extract({
            "schema_version": 2,
            "language": "ko",
            "choice_format": "①~④",
            "choice_count": 4,
            "point_label": "없음",
            "max_education_level": "고교",
            "subject": "국어",
        })
        b = build_evidence(text, ex)
        p, reason = gate(b)
        self.assertNotEqual(reason, "gate:strong_csat_form")

    def test_strong_csat_rejects_five_choice_without_pt_or_qn(self):
        # gongmuwon_03055-style
        text = (
            "다음 글을 읽고 물음에 답하시오. 가장 적절한 것은?\n"
            "① 가\n② 나\n③ 다\n④ 라\n⑤ 마\n"
        )
        ex = parse_extract({
            "schema_version": 2,
            "language": "ko",
            "choice_format": "①~⑤",
            "choice_count": 5,
            "point_label": "없음",
            "question_number": None,
            "max_education_level": "고교",
            "subject": "영어",
        })
        b = build_evidence(text, ex)
        p, reason = gate(b)
        self.assertNotEqual(reason, "gate:strong_csat_form")


if __name__ == "__main__":
    unittest.main()
