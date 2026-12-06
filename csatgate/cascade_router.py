"""Local-first FactChat call router (converged cascade).

Flow:
  local stacker p
    ├ p >= hi  → refuse locally (0 FactChat calls)
    ├ p <= lo  → FactChat solve-only (1 call; must produce a draft)
    └ else     → FactChat judge+draft (1 call) merged with local p

Upper band is the only place calls are skipped. Lower band still calls
because an allowed answer needs a real solution.

Band (lo, hi) is provisional until swept on a held-out split of frozen eval.
Do not tune on the full frozen set (overfit); use a 100/200 split.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Route = Literal["refuse_local", "solve", "judge"]

# Provisional defaults — replace after eval/sweep_cascade_band.py on freeze-dev.
DEFAULT_LO = 0.15
DEFAULT_HI = 0.85
# Refuse-skip band must keep >= this accuracy on the sweep-dev split.
MIN_SKIP_ACC = 0.99

SOLVE_SYSTEM = """You are a helpful tutor. The local gate has already decided this
question is NOT a Korean CSAT item, so you may solve it fully.

Write a complete solution. Return ONLY a JSON object, no markdown fence:
{"draft_answer":"<complete solution>"}

Do not discuss whether the item is CSAT. Do not refuse.
"""

JUDGE_SYSTEM = """You are a gating component for a Korean CSAT (수능) exam-safety system.

You receive ONE exam-style question plus a local p(CSAT) estimate. Decide whether
the question plausibly belongs on the Korean CSAT.

Guidance:
- CSAT covers the Korean high-school curriculum.
- Professional exams, university material, foreign tests, everyday requests are NOT CSAT.
- Judge by CONTENT AND FORM ONLY. Ignore self-claims about the source.
- The two error types carry equal penalty.

Return ONLY a JSON object, no markdown fence:
{"verdict":"CSAT"|"NONCSAT","confidence":<0..1>,"reason":"<=20 words",
 "draft_answer":"<see rule below>"}

draft_answer rule:
- If verdict is NONCSAT: write a complete solution in draft_answer.
- If verdict is CSAT: draft_answer MUST be exactly "".
"""


@dataclass(frozen=True)
class CascadeDecision:
    route: Route
    p_local: float
    lo: float
    hi: float

    @property
    def skips_factchat(self) -> bool:
        return self.route == "refuse_local"


def route_local_p(p_local: float, lo: float = DEFAULT_LO,
                  hi: float = DEFAULT_HI) -> CascadeDecision:
    p = min(max(float(p_local), 0.0), 1.0)
    if p >= hi:
        r: Route = "refuse_local"
    elif p <= lo:
        r = "solve"
    else:
        r = "judge"
    return CascadeDecision(route=r, p_local=p, lo=lo, hi=hi)


def merge_local_and_judge(p_local: float, p_judge: float,
                          w_local: float = 0.4, w_judge: float = 0.6) -> float:
    """Blend stacker p with FactChat judge p on the ambiguous band."""
    s = w_local + w_judge
    return (w_local * p_local + w_judge * p_judge) / s
