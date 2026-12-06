"""Stratified probe20 must not be casual-only; kice_en text comes from pool."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.cache_extracts import (  # noqa: E402
    PROBE20_KICE_EN_TEXT,
    PROBE20_MIN_IMAGES,
    PROBE20_QUOTAS,
    PROBE20_TEXT_FIRST,
    _is_image,
    _is_kice_english_text,
    _stratum,
    inject_kice_en_text,
    stratified_sample,
)


class StratifyProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "data" / "frozen_eval.jsonl"
        cls.rows = [
            json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        pool_path = ROOT / "data" / "pool.jsonl"
        cls.pool = [
            json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]

    def test_file_order_is_casual_first(self):
        first = [r["id"] for r in self.rows[:8]]
        self.assertTrue(all(i.startswith("casual_") for i in first))

    def test_probe20_covers_buckets_and_images(self):
        picked = stratified_sample(
            self.rows, PROBE20_QUOTAS, seed=0,
            min_images=PROBE20_MIN_IMAGES,
            text_first=PROBE20_TEXT_FIRST,
        )
        self.assertEqual(len(picked), sum(PROBE20_QUOTAS.values()))
        strata = {_stratum(it) for it in picked}
        for need in ("kice", "mopyeong", "cpa", "civil", "casual", "saningong"):
            self.assertIn(need, strata, msg=need)
        self.assertGreaterEqual(
            sum(1 for it in picked if _is_image(it)), PROBE20_MIN_IMAGES,
        )
        casual_n = sum(1 for it in picked if _stratum(it) == "casual")
        self.assertEqual(casual_n, 1)

    def test_kice_en_text_injected_from_pool(self):
        base = stratified_sample(
            self.rows, PROBE20_QUOTAS, seed=0,
            min_images=PROBE20_MIN_IMAGES,
            text_first=PROBE20_TEXT_FIRST,
        )
        items = inject_kice_en_text(
            base, self.pool, n=PROBE20_KICE_EN_TEXT, seed=0,
        )
        en = [it for it in items if it.get("probe_layer") == "kice_en_text"]
        self.assertEqual(len(en), PROBE20_KICE_EN_TEXT)
        for it in en:
            self.assertTrue(_is_kice_english_text(it), msg=it.get("id"))
            self.assertFalse(_is_image(it))
        civil = [it for it in items if _stratum(it) == "civil"]
        self.assertGreaterEqual(len(civil), 3)


if __name__ == "__main__":
    unittest.main()
