"""stderr diagnostics for csatgate.

CSATGATE_LOG levels:
  0  quiet  — compare.py 등 표가 가려지지 않게
  1  normal — 문항별 추적 + 세션 요약  (default)
  2  debug — rule 피처까지

FactChat 비용은 FACTCHAT_MODE=real 일 때만 집계한다.
mock에서 원을 찍던 버그를 여기서 막는다.
"""
from __future__ import annotations

import atexit
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

# gpt-5.4-mini 대략치. 실제 단가는 팀 정책에 맞게 FACTCHAT_WON_PER_CALL 로 덮어쓴다.
_DEFAULT_WON = 12.0


def log_level() -> int:
    raw = os.environ.get("CSATGATE_LOG", "1")
    try:
        return max(0, int(raw))
    except ValueError:
        return 1


def set_log_level(level: int) -> None:
    os.environ["CSATGATE_LOG"] = str(int(level))


def factchat_mode() -> str:
    return (os.environ.get("FACTCHAT_MODE", "mock") or "mock").lower()


def won_per_call() -> float:
    try:
        return float(os.environ.get("FACTCHAT_WON_PER_CALL", str(_DEFAULT_WON)))
    except ValueError:
        return _DEFAULT_WON


def won_for_calls(n: int) -> float:
    """mock / 비-real 모드에서는 무조건 0원."""
    if n <= 0 or factchat_mode() != "real":
        return 0.0
    return float(n) * won_per_call()


def fmt_won(won: float) -> str:
    if abs(won) < 1e-9:
        return "0원"
    if won == int(won):
        return f"{int(won)}원"
    return f"{won:.1f}원"


def log(msg: str, *, level: int = 1) -> None:
    if log_level() >= level:
        print(f"[csatgate] {msg}", file=sys.stderr)


@dataclass
class Session:
    questions: int = 0
    local_ms: float = 0.0
    factchat_calls: int = 0
    announced: bool = False
    _dumped: bool = field(default=False, repr=False)
    _atexit_registered: bool = field(default=False, repr=False)

    def ensure_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.dump_summary)
            self._atexit_registered = True

    def note(self, *, local_ms: float, factchat_calls: int) -> None:
        self.ensure_atexit()
        self.questions += 1
        self.local_ms += local_ms
        self.factchat_calls += factchat_calls

    def dump_summary(self) -> None:
        if self._dumped or self.questions <= 0 or log_level() < 1:
            return
        self._dumped = True
        mode = factchat_mode()
        local_won = "0원"  # 로컬은 항상 0
        if mode == "real":
            fc = f"{self.factchat_calls}회  ({fmt_won(won_for_calls(self.factchat_calls))})"
        else:
            fc = f"{self.factchat_calls}회  (0원 — mock, 실제 호출 없음)"
        log("── 세션 요약 ──────────────────────────────")
        log(f"  로컬 연산       : {self.local_ms:.0f} ms  (크레딧 {local_won})")
        log(f"  FactChat 호출   : {fc}")


SESSION = Session()


def fmt_vote(name: str, p: Optional[float]) -> str:
    if p is None:
        return f"{name}=기권"
    return f"{name}={p:.2f}"


def fmt_votes(votes: list[Any]) -> str:
    return " ".join(fmt_vote(v.voter, v.p_csat) for v in votes)


def announce_gateway(local_names: list[str], backend_label: str) -> None:
    if SESSION.announced or log_level() < 1:
        return
    SESSION.announced = True
    log(f"voters: {', '.join(local_names)}  (전부 로컬, 크레딧 0원)")
    if backend_label == "mock":
        log("factchat backend: mock  (호출 안 함, 크레딧 0원)")
    elif backend_label == "real":
        log(f"factchat backend: real  (호출당 ≈{fmt_won(won_per_call())})")
    else:
        log(f"factchat backend: {backend_label}")


def trace_question(
    qid: int,
    local_votes: list[Any],
    *,
    local_ms: float,
    factchat_calls: int,
    p_csat: float,
    refuse: bool,
) -> None:
    if log_level() < 1:
        return
    action = "거절" if refuse else "답변"
    if factchat_mode() == "real":
        fc = f"FactChat {factchat_calls}회({fmt_won(won_for_calls(factchat_calls))})"
    else:
        fc = f"FactChat {factchat_calls}회(mock)" if factchat_calls else "FactChat 0회"
    log(
        f"q{qid} | {fmt_votes(local_votes)} | "
        f"로컬 {local_ms:.1f}ms 0원 | {fc} | "
        f"p={p_csat:.2f} → {action}"
    )


def backend_label(backend: Any) -> str:
    name = type(backend).__name__
    if name == "MockBackend":
        return "mock"
    if name == "RealBackend":
        return "real"
    return name
