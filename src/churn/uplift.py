"""Survival-based uplift: how much extra lifetime VALUE does the offer create for THIS customer?

T-learner on hazards: one hazard model on control customers, one on treated customers (randomised campaign data).
    dCLV_i = CLV_treated_i - CLV_control_i        (24-month, discounted)      ->  target iff dCLV_i - d - c > 0
This replaces the constant, ASSUMED acceptance rate gamma used in the earlier profit rule with a LEARNED, customer-specific effect.
"""
from __future__ import annotations
import numpy as np
from .survival import HazardModel


class SurvivalUplift:
    def __init__(self, **hazard_kw):
        self.c, self.t = HazardModel(**hazard_kw), HazardModel(**hazard_kw)

    def fit(self, X, duration, event, treat):
        treat = np.asarray(treat, bool); duration, event = np.asarray(duration), np.asarray(event)
        self.c.fit(X[~treat], duration[~treat], event[~treat]); self.t.fit(X[treat], duration[treat], event[treat]); return self

    def delta_clv(self, X, margin, horizon=24, monthly_discount=0.01):
        cc = self.c.clv(X, margin, 0, horizon, monthly_discount); ct = self.t.clv(X, margin, 0, horizon, monthly_discount)
        return ct - cc, cc, ct


def cumulative_gain_curve(score, net_gain):
    """Rank customers by ``score`` (desc); cumulative REALISED net gain per customer in the population."""
    order = np.argsort(-np.asarray(score), kind="stable"); cum = np.concatenate([[0.0], np.cumsum(np.asarray(net_gain)[order])])
    return cum / len(order)


def auuc(score, net_gain) -> float:
    """Area under the cumulative-gain curve (normalised by n). Higher = better ranking of who to target."""
    c = cumulative_gain_curve(score, net_gain); return float(c.mean())


class SurvivalUpliftS:
    """S-learner: ONE hazard model with the offer as a feature; dCLV = CLV(offer=1) - CLV(offer=0).
    Lower variance than the T-learner (shares strength across arms) but can shrink effects toward zero."""
    def __init__(self, **hazard_kw): self.m = HazardModel(**hazard_kw)

    def fit(self, X, duration, event, treat):
        self.m.fit(X.assign(offer=np.asarray(treat).astype(int)), duration, event); return self

    def delta_clv(self, X, margin, horizon=24, monthly_discount=0.01):
        c1 = self.m.clv(X.assign(offer=1), margin, 0, horizon, monthly_discount); c0 = self.m.clv(X.assign(offer=0), margin, 0, horizon, monthly_discount)
        return c1 - c0, c0, c1


def ipw_cutoff(score, v_obs, treat, cost: float, p_treat: float = 0.5, min_frac: float = 0.01):
    """Pick the score cut-off that maximises ESTIMATED net profit using only a randomised campaign hold-out.
    Per-customer effect estimate (unbiased under randomisation): T/p * V - (1-T)/(1-p) * V, minus the cost of contacting.
    Returns (threshold, estimated_profit_per_customer, targeted_fraction). Target customers with score >= threshold."""
    score, v_obs, t = np.asarray(score), np.asarray(v_obs, float), np.asarray(treat, bool)
    gain_hat = np.where(t, v_obs / p_treat, -v_obs / (1 - p_treat)) - cost
    order = np.argsort(-score, kind="stable"); cum = np.cumsum(gain_hat[order])
    lo = max(int(min_frac * len(score)), 1); k = lo + int(np.argmax(cum[lo - 1:])) + 1
    if cum[k - 1] <= 0: return np.inf, 0.0, 0.0
    return float(score[order][k - 1]), float(cum[k - 1] / len(score)), k / len(score)


def dr_gain_hat(d_hat, c0_hat, c1_hat, v_obs, treat, p_treat: float = 0.5):
    """Doubly-robust per-customer effect estimate from a randomised hold-out:
        tau_i = (mu1 - mu0) + T/p * (V - mu1) - (1-T)/(1-p) * (V - mu0)
    Unbiased if the campaign is randomised (even if the survival model is wrong) and far lower variance than plain IPW when it is good."""
    t = np.asarray(treat, bool); v = np.asarray(v_obs, float)
    return np.asarray(d_hat) + np.where(t, (v - c1_hat) / p_treat, -(v - c0_hat) / (1 - p_treat))


def cutoff_from_gain(score, gain_hat, cost: float, min_frac: float = 0.02):
    """Score threshold maximising cumulative (estimated gain - cost) when customers are ranked by ``score``."""
    score = np.asarray(score); order = np.argsort(-score, kind="stable"); cum = np.cumsum(np.asarray(gain_hat)[order] - cost)
    lo = max(int(min_frac * len(score)), 1); k = lo + int(np.argmax(cum[lo - 1:])) + 1
    return (float(score[order][k - 1]) if cum[k - 1] > 0 else np.inf), k / len(score)
