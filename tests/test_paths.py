"""Repo-relative image path helpers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.paths import (  # noqa: E402
    looks_like_windows_abs,
    resolve_image,
    to_repo_rel,
)


class PathHelperTests(unittest.TestCase):
    def test_windows_abs_detected(self):
        self.assertTrue(looks_like_windows_abs(r"C:\2026_nlp_project\data\x.jpg"))
        self.assertTrue(looks_like_windows_abs("C:/foo/bar.jpg"))
        self.assertFalse(looks_like_windows_abs("data/frozen_eval_images/x.jpg"))

    def test_to_repo_rel_posix(self):
        p = ROOT / "data" / "frozen_eval.jsonl"
        rel = to_repo_rel(p)
        self.assertEqual(rel, "data/frozen_eval.jsonl")
        self.assertNotIn("\\", rel)
        self.assertFalse(looks_like_windows_abs(rel))

    def test_frozen_images_resolve(self):
        import json
        path = ROOT / "data" / "frozen_eval.jsonl"
        if not path.is_file():
            self.skipTest("no frozen_eval")
        rows = [
            json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        imgs = [r for r in rows if r.get("type") == "image" or r.get("image_path")]
        self.assertGreater(len(imgs), 0)
        for r in imgs:
            self.assertFalse(looks_like_windows_abs(str(r.get("image_path") or "")))
            self.assertIsNotNone(resolve_image(r), msg=r.get("id"))


if __name__ == "__main__":
    unittest.main()
