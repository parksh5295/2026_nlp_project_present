"""Regression: LaTeX backslashes in draft_answer must not drop the extract."""
from __future__ import annotations

import json
import unittest

from csatgate.extract import _escape_invalid_backslashes, _loads_extract_json


class JsonRepairTests(unittest.TestCase):
    def test_valid_json_unchanged(self):
        s = '{"draft_answer": "값은 \\\\pi \\n 줄바꿈", "subject": "수학"}'
        d = _loads_extract_json(s)
        self.assertEqual(d["draft_answer"], "값은 \\pi \n 줄바꿈")

    def test_unescaped_latex_repaired(self):
        # Model wrote \( and \) raw: invalid JSON escapes.
        s = ('{"draft_answer": "정답은 \\(T=2\\\\pi\\\\sqrt{\\\\ell}\\) 이다", '
             '"subject": "과학"}')
        with self.assertRaises(json.JSONDecodeError):
            json.loads(s)
        d = _loads_extract_json(s)
        self.assertIsNotNone(d)
        self.assertIn("\\(T=2\\pi", d["draft_answer"])
        self.assertIn("\\)", d["draft_answer"])
        self.assertEqual(d["subject"], "과학")

    def test_pair_not_double_escaped(self):
        self.assertEqual(_escape_invalid_backslashes('a\\\\pi'), 'a\\\\pi')
        self.assertEqual(_escape_invalid_backslashes('a\\(b'), 'a\\\\(b')

    def test_garbage_still_none(self):
        self.assertIsNone(_loads_extract_json("ATTEMPT"))


if __name__ == "__main__":
    unittest.main()
