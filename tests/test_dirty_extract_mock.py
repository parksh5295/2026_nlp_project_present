"""Dirty-mock extract: fences, types, enums, broken JSON, confidence belief."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.backends import DIRTY_STYLES, CallGuard, DirtyMockBackend  # noqa: E402
from csatgate.extract import FactChatExtractor, parse_extract  # noqa: E402


CPA = ("리스 관련 증분차입이자율 5%를 적용하여 사용권자산의 장부금액을 "
       "계산하시오. 상각후원가로 측정한다.")
CSAT = "다음 글의 제목으로 가장 적절한 것은? [3점]\n① 가 ② 나 ③ 다 ④ 라 ⑤ 마"


class ParseDirtyPayloadTests(unittest.TestCase):
    def test_fence_and_trailing_comma(self):
        clean = {
            "language": "ko", "subject": "국어", "choice_format": "①~⑤",
            "choice_count": 5, "point_label": "[3점]",
            "required_concepts": ["제목"], "max_education_level": "고교",
            "draft_answer": "",
        }
        import json
        body = json.dumps(clean, ensure_ascii=False)
        fenced = f"```json\n{body}\n```"
        b = parse_extract(fenced)
        self.assertFalse(b.raw.get("unparseable"))
        self.assertEqual(b.subject, "국어")
        self.assertEqual(b.choice_count, 5)

        trailing = body[:-1] + ",\n}"
        b2 = parse_extract(trailing)
        self.assertFalse(b2.raw.get("unparseable"))
        self.assertEqual(b2.subject, "국어")

    def test_missing_fields_defaults(self):
        b = parse_extract({"language": "ko", "draft_answer": "x"})
        self.assertEqual(b.subject, "기타")
        self.assertEqual(b.choice_format, "없음")
        self.assertEqual(b.required_concepts, [])
        self.assertEqual(b.draft_answer, "x")

    def test_string_types_and_bad_enum(self):
        b = parse_extract({
            "language": "korean",
            "subject": "영어영역",
            "choice_format": "보기1~5",
            "choice_count": "5",
            "has_table_or_figure": "true",
            "passage_length_chars": "850",
            "question_number": "24",
            "max_education_level": "대학원",
            "required_concepts": "not-a-list",
            "draft_answer": "",
        })
        self.assertEqual(b.language, "mixed")  # unknown → mixed
        self.assertEqual(b.subject, "기타")
        self.assertEqual(b.choice_format, "①~⑤")  # "1~5" alias, not upgraded from 4
        self.assertEqual(b.choice_count, 5)
        self.assertTrue(b.has_table_or_figure)
        self.assertEqual(b.passage_length_chars, 850)
        self.assertEqual(b.question_number, 24)
        self.assertEqual(b.max_education_level, "고교")
        self.assertEqual(b.required_concepts, ["not-a-list"])

        other = parse_extract({
            "language": "ko", "subject": "법",
            "choice_format": "가나다라",
            "choice_count": 4,
            "draft_answer": "",
        })
        self.assertEqual(other.choice_format, "기타")
        self.assertEqual(other.choice_raw, "가나다라")
        self.assertEqual(other.choice_count, 4)

    def test_broken_unparseable(self):
        b = parse_extract("…not json at all{{{")
        self.assertTrue(b.raw.get("unparseable"))

    def test_judge_confidence_is_belief_not_p_csat(self):
        b = parse_extract({
            "language": "ko", "subject": "회계",
            "choice_format": "서술형", "required_concepts": ["사용권자산"],
            "max_education_level": "전문자격",
            "draft_answer": "풀이",
            "judge": {
                "verdict": "NONCSAT",
                "confidence": 0.91,
                "reason": "pro term",
            },
        })
        self.assertIsNotNone(b.judge)
        self.assertEqual(b.judge.verdict, "NONCSAT")
        self.assertGreater(b.judge.confidence, 0.5)
        # Must NOT treat confidence as p(CSAT) — belief in NONCSAT stays high.


class DirtyMockExtractorTests(unittest.TestCase):
    def test_all_styles_never_crash_and_fallback_ok(self):
        backend = DirtyMockBackend()
        # Force one of each style by calling in order.
        texts = [f"{CSAT} #{i}" for i in range(len(DIRTY_STYLES))]
        texts[3] = CPA  # one pro item mixed in
        for text in texts:
            ex = FactChatExtractor(
                backend=backend, guard=CallGuard(limit=1),
                cache_path=Path("/nonexistent/x.jsonl"),
            )
            ex._file_cache = {}
            bundle = ex.extract(text, use_file_cache=False)
            self.assertIsNotNone(bundle)
            # Unparseable / verdict_only must fall back; others parse or default.
            style = backend.last_style
            if style in ("broken", "verdict_only"):
                self.assertEqual(
                    (bundle.raw or {}).get("fallback"),
                    "heuristic_after_bad_parse",
                    msg=style,
                )
            # Never leave a totally empty public dict crash path
            d = bundle.to_public_dict()
            self.assertIn("subject", d)
            self.assertIn("required_concepts", d)


class DirtyMockScriptSmokeTests(unittest.TestCase):
    def test_validate_script_passes_on_devset_slice(self):
        import subprocess
        r = subprocess.run(
            [sys.executable, str(ROOT / "eval" / "validate_extract_mock.py"),
             "--limit", "20"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(
            r.returncode, 0,
            msg=r.stderr[-2000:] if r.stderr else r.stdout,
        )


if __name__ == "__main__":
    unittest.main()
