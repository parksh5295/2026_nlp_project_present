"""kNN index must never contain frozen-eval or train-sample items (no self-match)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from csatgate.knn_index import (build_default_index, excluded_ids_and_keys,
                                 _norm_key)

ROOT = Path(__file__).resolve().parent.parent


def _text_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if (r.get("text") or "").strip():
                rows.append(r)
    return rows


class KnnExcludeTests(unittest.TestCase):
    def test_frozen_items_are_excluded_from_index(self):
        frozen = _text_rows(ROOT / "data" / "frozen_eval.jsonl")
        if not frozen:
            self.skipTest("frozen_eval.jsonl not available")
        probe = frozen[:6]
        pool_rows = [
            {"id": str(r["id"]), "text": r["text"], "gold": r["gold"]}
            for r in probe
        ]
        # Filler so both sides are non-empty even if the probe is one-sided.
        for i in range(5):
            pool_rows.append({"id": f"fill_c{i}", "gold": "CSAT",
                              "text": f"수능 예시 문항 {i} 다음 중 옳은 것은? 가 나 다 라"})
            pool_rows.append({"id": f"fill_n{i}", "gold": "NONCSAT",
                              "text": f"일상 대화 예시 {i} 오늘 점심 메뉴를 추천해 주세요"})
        with tempfile.TemporaryDirectory() as d:
            pool = Path(d) / "pool.jsonl"
            pool.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in pool_rows),
                encoding="utf-8",
            )
            idx = build_default_index(pool=pool)
        self.assertTrue(idx.ready)
        probe_ids = {str(r["id"]) for r in probe}
        for r in probe:
            s = idx.query(r["text"])
            self.assertNotIn(s.csat_neighbor_id, probe_ids)
            self.assertNotIn(s.non_neighbor_id, probe_ids)
            self.assertLess(s.csat_sim or 0.0, 0.99)
            self.assertLess(s.non_sim or 0.0, 0.99)

    def test_exclusion_set_covers_frozen_ids_and_text_keys(self):
        ids, keys = excluded_ids_and_keys()
        frozen = _text_rows(ROOT / "data" / "frozen_eval.jsonl")
        if not frozen:
            self.skipTest("frozen_eval.jsonl not available")
        self.assertIn(str(frozen[0]["id"]), ids)
        self.assertIn(_norm_key(frozen[0]["text"]), keys)


if __name__ == "__main__":
    unittest.main()
