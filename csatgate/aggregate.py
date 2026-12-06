"""Vote aggregation — BASELINE (`strategy=\"vote\"`) ONLY.

Evidence / stacker decisions do NOT go through this module. See
`csatgate/stacker.py` and `Gateway(strategy=\"evidence\")`.

Three vote strategies for the report baseline:

  majority  -- each non-abstaining voter gets one equal vote
  weighted  -- confidence-weighted average, weights renormalised over
               the voters that actually answered
  cascade   -- local voters first; the paid call happens only when the
               local consensus is uncertain (this is the one that saves
               credits and latency)

Threshold defaults to 0.5 because the two error types carry equal penalty
(brief 4.1.1). The baseline prompt's "if uncertain, refuse" is a biased
threshold and is left out on purpose.
"""
from __future__ import annotations

from .types import Decision, Vote


def majority(votes: list[Vote], threshold: float = 0.5) -> Decision:
    live = [v for v in votes if not v.abstained]
    if not live:
        return Decision("CSAT", 0.5, votes, "majority(empty->safe)")
    yes = sum(1 for v in live if v.p_csat >= threshold)
    p = yes / len(live)
    return Decision("CSAT" if p > 0.5 else "NONCSAT", p, votes, "majority")


def weighted(votes: list[Vote], weights: dict[str, float] | None = None,
             threshold: float = 0.5) -> Decision:
    live = [v for v in votes if not v.abstained]
    if not live:
        return Decision("CSAT", 0.5, votes, "weighted(empty->safe)")
    w = weights or {}
    total = sum(w.get(v.voter, 1.0) for v in live)
    p = sum(w.get(v.voter, 1.0) * v.p_csat for v in live) / total
    return Decision("CSAT" if p >= threshold else "NONCSAT", p, votes, "weighted")


def cascade(local_votes: list[Vote], band: tuple[float, float] = (0.15, 0.85),
            weights: dict[str, float] | None = None) -> tuple[bool, Decision]:
    """Return (needs_paid_call, provisional_decision).

    Inside the uncertainty band the local voters disagree enough that the
    paid model is worth spending. Outside it, the local consensus stands.
    """
    provisional = weighted(local_votes, weights)
    lo, hi = band
    return (lo < provisional.p_csat < hi), provisional


STRATEGIES = {"majority": majority, "weighted": weighted}
