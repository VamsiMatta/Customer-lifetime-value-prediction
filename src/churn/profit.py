"""Profit-driven retention decisioning.

Economic model (after Verbraken et al., 2012, adapted to customer-specific CLV)
-------------------------------------------------------------------------------
Targeting customer i with a retention offer costs contact cost ``c`` and offer cost ``d``.
  * i is a churner      : accepts with prob ``gamma`` -> value gamma*(CLV_i - d) - c
  * i is a non-churner  : takes the offer anyway     -> value -(c + d)
  * not targeted        : value 0

With a *calibrated* churn probability p_i the expected value of targeting is
    EV_i = p_i * (gamma*(CLV_i - d) - c) - (1 - p_i) * (c + d)
which is positive iff
    p_i > t_i = (c + d) / (gamma*(CLV_i - d) + d)          <- Bayes-optimal, customer-specific
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class CostParams:
    gamma: float = 0.30   # offer acceptance rate among churners
    d: float = 10.0       # offer cost
    c: float = 1.0        # contact cost

    def as_dict(self): return asdict(self)


def bayes_threshold(clv, params: CostParams):
    clv = np.asarray(clv, float)
    return (params.c + params.d) / (params.gamma * (clv - params.d) + params.d)


def expected_value(p, clv, params: CostParams):
    p, clv = np.asarray(p, float), np.asarray(clv, float)
    return p * (params.gamma * (clv - params.d) - params.c) - (1 - p) * (params.c + params.d)


def realized_profit(y, target, clv, params: CostParams, per_customer: bool = True) -> float:
    """Profit realised on labelled data when ``target`` (bool mask) receives an offer."""
    y, target, clv = np.asarray(y), np.asarray(target, bool), np.asarray(clv, float)
    gain = np.where(y == 1, params.gamma * (clv - params.d) - params.c, -(params.c + params.d))
    total = float(gain[target].sum())
    return total / len(y) if per_customer else total


def oracle_profit(y, clv, params: CostParams) -> float:
    """Upper bound: target exactly the churners (perfect classifier)."""
    return realized_profit(y, np.asarray(y) == 1, clv, params)


def max_profit_ranking(y, p, clv, params: CostParams):
    """Verbraken's MP: best profit over all 'target top-k by p' cut-offs. Returns (profit, frac)."""
    y, p, clv = np.asarray(y), np.asarray(p), np.asarray(clv, float)
    order = np.argsort(-p, kind="stable")
    gain = np.where(y == 1, params.gamma * (clv - params.d) - params.c, -(params.c + params.d))[order]
    cum = np.concatenate([[0.0], np.cumsum(gain)])
    k = int(np.argmax(cum))
    return cum[k] / len(y), k / len(y)


def best_global_threshold(y, p, clv, params: CostParams, objective: str = "profit", grid=None) -> float:
    """Tune a single threshold on validation data. objective in {'profit','f1'}."""
    grid = np.linspace(0.02, 0.9, 89) if grid is None else grid
    y, p = np.asarray(y), np.asarray(p)
    best_t, best_v = 0.5, -np.inf
    for t in grid:
        tgt = p >= t
        if objective == "profit":
            v = realized_profit(y, tgt, clv, params)
        else:
            tp = (tgt & (y == 1)).sum(); fp = (tgt & (y == 0)).sum(); fn = (~tgt & (y == 1)).sum()
            v = 2 * tp / max(2 * tp + fp + fn, 1)
        if v > best_v:
            best_t, best_v = float(t), v
    return best_t
