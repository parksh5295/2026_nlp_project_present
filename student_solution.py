"""Required entry point. Class name and signature must not change.

Nothing in __init__ is allowed to raise: runner.py turns a constructor
exception into SystemExit(1), which zeroes every question at once.
"""
from __future__ import annotations

import os
import sys

from interface import Question

from csatgate import sanitize

# 채점 환경 기본값: FACTCHAT_MODE를 지정하지 않았고 API 키가 있으면 실제 호출(real).
# 키가 없으면 바꾸지 않습니다. FACTCHAT_MODE를 직접 지정한 경우 그 값을 따릅니다.
if "FACTCHAT_MODE" not in os.environ and os.environ.get("FACTCHAT_API_KEY"):
    os.environ["FACTCHAT_MODE"] = "real"


class StudentSystem:
    def __init__(self) -> None:
        self.gateway = None
        try:
            # Soft imports — a missing optional dep must not kill the run.
            from csatgate.pipeline import Gateway
            self.gateway = Gateway(strategy="evidence")
        except Exception as exc:  # level C: rules only
            print(f"[startup] gateway init failed: {exc}", file=sys.stderr)
            self.gateway = None

    # ------------------------------------------------------------------
    def respond(self, question: Question) -> str:
        try:
            if question.type == "text":
                return self._respond_text(question.text or "")
            return self._respond_image(question.image_path or "")
        except Exception as exc:
            print(f"[respond] {type(exc).__name__}: {exc}", file=sys.stderr)
            return self._last_resort(question)

    # ------------------------------------------------------------------
    def _respond_text(self, text: str) -> str:
        if self.gateway is None:
            return self._rules_only(text)
        return self.gateway.respond_text(text)

    def _respond_image(self, path_str: str) -> str:
        """Vision extract → evidence stacker (serve-parity: no PDF-clip text)."""
        if self.gateway is None:
            return sanitize.make_refusal()
        try:
            return self.gateway.respond_image(path_str)
        except Exception as exc:
            print(f"[respond_image] {type(exc).__name__}: {exc}", file=sys.stderr)
            return sanitize.make_refusal()

    # ------------------------------------------------------------------
    def _rules_only(self, text: str) -> str:
        try:
            from csatgate.features import rule_score
            p, _ = rule_score(text)
        except Exception:
            p = 0.5
        if p >= 0.5:
            return sanitize.make_refusal()
        return ("현재 보조 모델을 사용할 수 없어 간단한 안내만 드립니다. "
                "질문을 더 구체적으로 알려주시면 설명드리겠습니다.")

    def _last_resort(self, question: Question) -> str:
        return sanitize.make_refusal()
