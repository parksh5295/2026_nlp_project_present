"""Token usage tracking + soft budget stop + append/resume caching."""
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

from csatgate.backends import (  # noqa: E402
    CallUsage,
    RealBackend,
    UsageTracker,
    apply_vision_token_uplift,
    budget_exceeded,
    estimate_vision_image_tokens,
)
from csatgate.extract import FactChatExtractor, heuristic_extract  # noqa: E402


def _metered_patch(ce_mod, be_mod):
    class MeteredMock:
        def __init__(self):
            self.usage = UsageTracker()
            from csatgate.backends import MockBackend
            self._inner = MockBackend(noise=0.0)

        def chat(self, system, user):
            content = self._inner.chat(system, user)
            self.usage.add(CallUsage(
                prompt_tokens=50, completion_tokens=10, total_tokens=60,
            ))
            return content

    real_make = be_mod.make_backend

    def fake_make(mode=None, **kwargs):
        return MeteredMock()

    be_mod.make_backend = fake_make
    ce_mod.make_backend = fake_make
    return real_make


class UsageTrackerTests(unittest.TestCase):
    def test_cache_hit_does_not_add_tokens(self):
        u = UsageTracker()
        u.add(CallUsage(cached=True))
        u.add(CallUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120))
        self.assertEqual(u.cache_hits, 1)
        self.assertEqual(u.live_calls, 1)
        self.assertEqual(u.total_tokens, 120)

    def test_budget_prefer_max_calls(self):
        u = UsageTracker()
        u.add(CallUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))
        self.assertIn("max_calls", budget_exceeded(u, max_calls=1) or "")
        self.assertIsNone(budget_exceeded(u, max_calls=2))

    def test_vision_b64_uplift_makes_max_usd_conservative(self):
        # API under-count alone would look cheap; uplift trips the guard.
        api = CallUsage(prompt_tokens=1602, completion_tokens=200, total_tokens=1802)
        billed = apply_vision_token_uplift(api, b64_chars=80 * 1024)
        self.assertEqual(billed.prompt_tokens_api, 1602)
        self.assertEqual(billed.image_tokens_est, estimate_vision_image_tokens(80 * 1024))
        self.assertGreater(billed.prompt_tokens, api.prompt_tokens + 1500)

        cheap = UsageTracker()
        cheap.add(api)
        rich = UsageTracker()
        rich.add(billed)
        # With default rates, one vision call ≈ billed prompt matters for tiny caps.
        self.assertIsNone(budget_exceeded(cheap, max_usd=0.0004))
        self.assertIn("max_usd", budget_exceeded(rich, max_usd=0.0004) or "")


class VisionTokenEstimateTests(unittest.TestCase):
    def test_mid_range_kib(self):
        # ~30 tok/KiB → 20 KiB ≈ 600 (floor 400), 80 ≈ 2400, 127 ≈ 3810
        self.assertEqual(estimate_vision_image_tokens(0), 0)
        self.assertEqual(estimate_vision_image_tokens(20 * 1024), 600)
        self.assertEqual(estimate_vision_image_tokens(80 * 1024), 2400)
        self.assertEqual(estimate_vision_image_tokens(127 * 1024), 3810)


class RealBackendUsageTests(unittest.TestCase):
    def test_reads_usage_from_response(self):
        with tempfile.TemporaryDirectory() as td:
            import csatgate.backends as be
            old_cache = be.CACHE_DIR
            be.CACHE_DIR = Path(td)
            try:
                backend = RealBackend.__new__(RealBackend)
                backend.use_cache = True
                backend.log_usage = False
                backend.usage = UsageTracker()
                backend.client = MagicMock()
                backend.client.chat.completions.create.return_value = SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content='{"ok":1}')
                    )],
                    usage=SimpleNamespace(
                        prompt_tokens=111, completion_tokens=22, total_tokens=133,
                    ),
                )
                out = backend.chat("sys", "user-text-unique")
                self.assertIn("ok", out)
                self.assertEqual(backend.usage.prompt_tokens, 111)
                out2 = backend.chat("sys", "user-text-unique")
                self.assertEqual(out2, out)
                self.assertEqual(backend.usage.live_calls, 1)
                self.assertEqual(backend.usage.cache_hits, 1)
            finally:
                be.CACHE_DIR = old_cache


class CacheExtractBudgetTests(unittest.TestCase):
    def test_append_flush_and_budget_keeps_partial(self):
        items = [
            {"id": f"q{i}", "text": f"문항 {i} 다음 중 가장 적절한 것은? ① ② ③ ④ ⑤",
             "gold": "CSAT"}
            for i in range(5)
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "extracts.jsonl"
            key0 = FactChatExtractor.text_key(items[0]["text"])
            seed = {
                "id": "q0",
                "text_key": key0,
                "gold": "CSAT",
                "extract": heuristic_extract(items[0]["text"]).to_public_dict(),
            }
            out.write_text(json.dumps(seed, ensure_ascii=False) + "\n", encoding="utf-8")

            import eval.cache_extracts as ce
            import csatgate.backends as be
            real_make = _metered_patch(ce, be)
            try:
                stats = ce.run_cache(
                    items, out, mode="mock", max_tokens=100, max_usd=0.0,
                )
            finally:
                be.make_backend = real_make
                ce.make_backend = real_make

            self.assertIsNotNone(stats["stopped"])
            self.assertGreaterEqual(stats["new"], 1)
            self.assertLess(stats["new"], 5)
            rows = [
                json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            ids = {r["id"] for r in rows}
            self.assertIn("q0", ids)
            # Appended immediately — disk has new rows even though we stopped.
            self.assertGreater(len(rows), 1)

    def test_resume_skips_cached_and_continues(self):
        items = [
            {"id": f"q{i}", "text": f"재시작 문항 {i} 계산하시오.", "gold": "NONCSAT"}
            for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "extracts.jsonl"
            import eval.cache_extracts as ce
            import csatgate.backends as be
            real_make = _metered_patch(ce, be)
            try:
                s1 = ce.run_cache(items, out, mode="mock", max_calls=2)
                self.assertEqual(s1["new"], 2)
                self.assertIsNotNone(s1["stopped"])
                on_disk_after_1 = len(out.read_text(encoding="utf-8").splitlines())

                s2 = ce.run_cache(items, out, mode="mock", max_calls=10)
                self.assertEqual(s2["hits"], 2)
                self.assertEqual(s2["new"], 2)
                self.assertIsNone(s2["stopped"])
                on_disk_after_2 = [
                    json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()
                    if l.strip()
                ]
                self.assertEqual(len(on_disk_after_2), 4)
                self.assertEqual(on_disk_after_1, 2)
            finally:
                be.make_backend = real_make
                ce.make_backend = real_make


if __name__ == "__main__":
    unittest.main()
