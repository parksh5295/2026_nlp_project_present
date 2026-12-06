"""Shared local-channel → p(CSAT) maps used by vote voters AND evidence features.

Keeping one formula avoids vote vs evidence feature drift when comparing
aggregation only (weighted avg vs stacker/gating).
"""
from __future__ import annotations

import math
from typing import Optional


def _sigmoid(z: float) -> float:
    if z >= 20:
        return 1.0
    if z <= -20:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def knn_p_csat(csat_sim: float | None, non_sim: float | None) -> float | None:
    """Cosine sims → p(CSAT). None if index unavailable."""
    if csat_sim is None or non_sim is None:
        return None
    # margin form (matches prior compare_local_agg / evidence channel)
    return _sigmoid(8.0 * (float(csat_sim) - float(non_sim)))


def oov_p_csat(n_oov: int, in_scope_hits: float = 0.0) -> float | None:
    """Curriculum OOV count → p(CSAT). None if no signal either way."""
    if n_oov <= 0 and in_scope_hits <= 0:
        return None
    return _sigmoid(0.4 * float(in_scope_hits) - 1.1 * float(n_oov))
