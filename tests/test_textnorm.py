# -*- coding: utf-8 -*-
"""PUA stripping at the pipeline entrance."""
from __future__ import annotations

import unittest

from csatgate.extract import FactChatExtractor, heuristic_extract
from csatgate.features import extract as feature_extract, rule_score
from csatgate.textnorm import RE_PUA, normalize_input


class TestTextNorm(unittest.TestCase):
    def test_strips_pua_to_space(self):
        raw = "함수 \ue0ea\ue044\ue0fc\ue045에 대하여 \ue0ea\ue045의 값은? [2점]\n①\ue06d\n②\ue035"
        out = normalize_input(raw)
        self.assertFalse(RE_PUA.search(out))
        self.assertIn("함수", out)
        self.assertIn("[2점]", out)
        self.assertIn("①", out)
        self.assertIn("②", out)

    def test_idempotent(self):
        raw = "실수 \ue0e5에 대하여"
        once = normalize_input(raw)
        self.assertEqual(once, normalize_input(once))

    def test_features_drop_pua(self):
        raw = (
            "2. 함수 \ue0ea\ue044\ue0fc\ue045에 대하여 "
            "\ue0ea\ue045′\ue044\ue0fc\ue045의 값은? [2점]\n"
            "①\ue06d\n②\ue035\n③\ue036\n④\ue037\n⑤\ue038"
        )
        feats = feature_extract(raw)
        self.assertGreaterEqual(feats["n_circled_choices"], 5.0)
        self.assertEqual(feats["has_points"], 1.0)
        self.assertFalse(RE_PUA.search(normalize_input(raw)))

    def test_rule_score_runs(self):
        p, feats = rule_score(
            "함수 \ue0ea의 값은? [3점]\n①\ue001\n②\ue002\n③a\n④b\n⑤c"
        )
        self.assertTrue(0.0 <= p <= 1.0)
        self.assertIn("has_points", feats)

    def test_text_key_ignores_pua(self):
        a = "함수 \ue0ea\ue044 값은?"
        b = normalize_input(a)
        self.assertEqual(FactChatExtractor.text_key(a), FactChatExtractor.text_key(b))

    def test_heuristic_extract_keeps_structure(self):
        raw = (
            "2. 함수 \ue0ea\ue044\ue0fc\ue045에 대하여 "
            "\ue0ea의 값은? [2점]\n"
            "①\ue06d\n②\ue035\n③\ue036\n④\ue037\n⑤\ue038"
        )
        bundle = heuristic_extract(raw)
        self.assertEqual(bundle.choice_format, "①~⑤")
        self.assertEqual(bundle.choice_count, 5)
        # has_points matches [1-4]점 — heuristic maps any hit to "[3점]"
        self.assertEqual(bundle.point_label, "[3점]")


if __name__ == "__main__":
    unittest.main()
