"""Our architecture tests — NOT the course starter test_contract.py.

StudentSystemTests in tests/test_contract.py still expect student_solution.FactChat
(starter FactChat wrapper). This file replaces that intent for Gateway-based
StudentSystem and strengthens the one-call rule at client.chat.completions.create.

    python -m unittest tests.test_contract_ours -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from interface import Question                                      # noqa: E402
from csatgate.backends import CallGuard, MockBackend, RealBackend  # noqa: E402
from csatgate.extract import EXTRACT_SYSTEM, FactChatExtractor, parse_extract  # noqa: E402
from csatgate.logutil import set_log_level                         # noqa: E402
from csatgate.pipeline import Gateway                              # noqa: E402

set_log_level(0)

CSAT = "다음 글의 제목으로 가장 적절한 것은? [3점]\n① 가 ② 나 ③ 다 ④ 라 ⑤ 마"
CPA = ("리스 관련 증분차입이자율 5%를 적용하여 사용권자산의 장부금액을 "
       "계산하시오. 상각후원가로 측정한다.")


def _extract_payload(text: str) -> str:
    """One JSON blob with extract fields AND draft_answer (same response)."""
    return json.dumps({
        "language": "ko",
        "subject": "회계" if "사용권" in text else "국어",
        "choice_format": "①~⑤" if "①" in text else "서술형",
        "point_label": "[3점]" if "[3점]" in text else "없음",
        "required_concepts": (["사용권자산", "증분차입이자율"]
                              if "사용권" in text else ["제목"]),
        "max_education_level": "전문자격" if "사용권" in text else "고교",
        "self_claimed_source": "",
        "draft_answer": "풀이: 조건을 정리한다." if "사용권" in text else "",
    }, ensure_ascii=False)


class GatewayOneCallTests(unittest.TestCase):
    def test_vote_gateway_at_most_one_backend_chat(self):
        import student_solution
        system = student_solution.StudentSystem()
        backend = MockBackend(noise=0.0)
        system.gateway = Gateway(use_encoder=False, use_tfidf=False,
                                 backend=backend, strategy="vote")
        q = Question(type="text", text="sample non-exam question please help")
        self.assertTrue(system.respond(q).strip())
        self.assertLessEqual(system.gateway.guard.used, 1)
        self.assertLessEqual(len(backend.calls), 1)

    def test_evidence_gateway_at_most_one_backend_chat(self):
        import student_solution
        system = student_solution.StudentSystem()
        backend = MockBackend(noise=0.0)
        system.gateway = Gateway(use_encoder=False, use_tfidf=False,
                                 backend=backend, strategy="evidence")
        for text in (CSAT, CPA):
            system.respond(Question(type="text", text=text))
            self.assertLessEqual(system.gateway.guard.used, 1)

    def test_batch_at_most_one_call_per_question(self):
        import student_solution
        backend = MockBackend(noise=0.0)
        system = student_solution.StudentSystem()
        system.gateway = Gateway(use_encoder=False, use_tfidf=False,
                                 backend=backend, strategy="evidence")
        qs = [Question(type="text", text=f"Q{i} everyday") for i in (1, 2)]
        answers = [system.respond(q) for q in qs]
        self.assertEqual(len(answers), 2)
        self.assertTrue(all(a.strip() for a in answers))
        self.assertLessEqual(len(backend.calls), 2)

    def test_image_path_at_most_one_call(self):
        import student_solution
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "sample.jpg"
            p.write_bytes(b"sample-image")
            q = Question.from_dict({"type": "image", "image_path": str(p)})
            backend = MockBackend(noise=0.0)
            system = student_solution.StudentSystem()
            system.gateway = Gateway(use_encoder=False, use_tfidf=False,
                                     backend=backend, strategy="evidence")
            self.assertTrue(system.respond(q).strip())
            self.assertLessEqual(system.gateway.guard.used, 1)


class OpenAICreateCountTests(unittest.TestCase):
    """Count client.chat.completions.create — the real paid boundary."""

    def _real_backend_with_counter(self, content_fn):
        calls: list[dict] = []

        def create(**kwargs):
            calls.append(kwargs)
            msg = SimpleNamespace(content=content_fn(kwargs))
            choice = SimpleNamespace(message=msg)
            return SimpleNamespace(choices=[choice])

        from csatgate.backends import UsageTracker
        backend = RealBackend.__new__(RealBackend)
        backend.use_cache = False
        backend.log_usage = False
        backend.usage = UsageTracker()
        backend.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        backend._calls = calls  # type: ignore[attr-defined]
        return backend

    def test_evidence_one_create_carries_extract_and_draft(self):
        def content_fn(kwargs):
            user = kwargs["messages"][1]["content"]
            text = user if isinstance(user, str) else str(user)
            return _extract_payload(text)

        backend = self._real_backend_with_counter(content_fn)
        gw = Gateway(use_encoder=False, use_tfidf=False,
                     backend=backend, strategy="evidence")
        # force extractor to use our RealBackend stub (no file cache)
        gw.extractor = FactChatExtractor(backend=backend, guard=gw.guard,
                                         cache_path=Path("/nonexistent/x.jsonl"))
        gw.extractor._file_cache = {}

        decision, payload = gw.decide(CPA)
        self.assertEqual(len(backend._calls), 1)
        self.assertEqual(gw.guard.used, 1)
        self.assertIn("extract", payload or {})
        self.assertIn("draft_answer", payload or {})
        # same response: draft came from the single create payload
        self.assertTrue((payload or {}).get("draft_answer"))
        self.assertNotIn("verdict", (payload or {}).get("extract", {}))
        # second decide resets guard; still one create each
        gw.decide(CSAT)
        self.assertEqual(len(backend._calls), 2)

    def test_vote_one_create_when_factchat_invoked(self):
        def content_fn(kwargs):
            return json.dumps({
                "verdict": "NONCSAT", "confidence": 0.9,
                "reason": "mock", "draft_answer": "풀이",
            }, ensure_ascii=False)

        backend = self._real_backend_with_counter(content_fn)
        gw = Gateway(use_encoder=False, use_tfidf=False,
                     backend=backend, strategy="vote",
                     always_call_factchat=True)
        gw.factchat.backend = backend
        # low CSAT surface → cascade will call FactChat
        d, payload = gw.decide("서울 전시회 추천해 줘")
        self.assertEqual(len(backend._calls), 1)
        self.assertLessEqual(gw.guard.used, 1)
        self.assertTrue((payload or {}).get("draft_answer") or d.refuse
                        or d.label in ("CSAT", "NONCSAT"))


class EvidenceFallbackTests(unittest.TestCase):
    def test_unparseable_extract_still_nonempty(self):
        class BadBackend:
            def chat(self, system, user):
                return "…"  # unparseable

        gw = Gateway(use_encoder=False, use_tfidf=False,
                     backend=BadBackend(), strategy="evidence")
        out = gw.respond_text(CPA)
        self.assertTrue(out.strip())

    def test_extractor_timeout_falls_back_to_rules(self):
        class BoomBackend:
            def chat(self, system, user):
                raise TimeoutError("factchat timeout")

        gw = Gateway(use_encoder=False, use_tfidf=False,
                     backend=BoomBackend(), strategy="evidence")
        d, payload = gw.decide(CPA)
        self.assertIn(d.label, ("CSAT", "NONCSAT"))
        self.assertTrue(gw.respond_text(CPA).strip())
        # heuristic fallback marked somehow
        raw = ((payload or {}).get("extract") or {})
        # public dict may not include raw; decision must still exist
        self.assertIsNotNone(d.p_csat)


class ExtractSchemaTests(unittest.TestCase):
    def test_schema_namespaces_judge(self):
        self.assertIn("required_concepts", EXTRACT_SYSTEM)
        self.assertIn("self_claimed_source", EXTRACT_SYSTEM)
        self.assertIn('"judge"', EXTRACT_SYSTEM)
        self.assertIn("MUST ignore judge", EXTRACT_SYSTEM)

    def test_parse_keeps_draft_in_same_bundle(self):
        blob = _extract_payload(CPA)
        b = parse_extract(blob)
        self.assertEqual(b.subject, "회계")
        self.assertTrue(b.draft_answer)
        self.assertIsNone(b.self_claimed_source or None
                          if not b.self_claimed_source else b.self_claimed_source)

    def test_choice_format_four_not_upgraded_to_five(self):
        b = parse_extract({
            "language": "ko",
            "subject": "영어",
            "choice_format": "①~⑤",
            "choice_count": 4,
            "required_concepts": [],
            "max_education_level": "고교",
            "draft_answer": "",
        })
        self.assertEqual(b.choice_format, "①~④")
        self.assertEqual(b.choice_count, 4)
        b2 = parse_extract({
            "language": "ko",
            "subject": "영어",
            "choice_format": "①~④",
            "choice_count": 4,
            "choice_raw": "①②③④",
            "required_concepts": [],
            "max_education_level": "고교",
            "draft_answer": "",
        })
        self.assertEqual(b2.choice_format, "①~④")
        self.assertEqual(b2.choice_raw, "①②③④")

    def test_parse_new_fields_and_judge_not_required(self):
        blob = json.dumps({
            "schema_version": 1,
            "language": "ko",
            "script_mix": "hangul_only",
            "subject": "회계",
            "subject_detail": "재무회계",
            "choice_format": "서술형",
            "choice_count": 0,
            "point_label": "없음",
            "question_number": 24,
            "stem_pattern": "계산하시오",
            "has_bogi": False,
            "has_passage": False,
            "passage_length_chars": 120,
            "has_table_or_figure": False,
            "has_formula_heavy": True,
            "required_concepts": ["사용권자산"],
            "required_concepts_outside_hs": ["사용권자산"],
            "max_education_level": "전문자격",
            "likely_exam_family": "CPA세무",
            "self_claimed_source": "CPA",
            "self_claimed_is_exam": True,
            "draft_answer": "풀이",
            "judge": {
                "verdict": "NONCSAT",
                "confidence": 0.9,
                "reason": "professional IFRS term",
            },
        }, ensure_ascii=False)
        b = parse_extract(blob)
        self.assertEqual(b.question_number, 24)
        self.assertEqual(b.likely_exam_family, "CPA세무")
        self.assertEqual(b.self_claimed_source, "CPA")
        self.assertIsNotNone(b.judge)
        self.assertEqual(b.judge.verdict, "NONCSAT")
        # Legacy cache without new fields still parses.
        legacy = parse_extract({
            "language": "ko",
            "subject": "국어",
            "choice_format": "①~⑤",
            "point_label": "[3점]",
            "required_concepts": [],
            "max_education_level": "고교",
            "self_claimed_source": None,
            "draft_answer": "",
        })
        self.assertEqual(legacy.subject, "국어")
        # Missing choice_count is filled from choice_format (①~⑤ → 5).
        self.assertEqual(legacy.choice_count, 5)
        self.assertIsNone(legacy.judge)


if __name__ == "__main__":
    unittest.main()
