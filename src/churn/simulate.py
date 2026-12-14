"""Large-scale subscription-churn simulator with KNOWN ground truth.

Why simulate?  Real churn data never reveals (a) a customer's true lifetime value or (b) what would have happened had the
offer been made/not made. A simulator with coupled potential outcomes (same random draw U for T0 and T1) gives both, so
CLV models and targeting policies can be scored against the truth at any scale (10^5 - 10^7 customers).
Results are a *simulation study* (complements, never replaces, real-data experiments) and must be reported as such.

Generative model (Weibull accelerated-failure-time):
    T0 = exp(mu(x)) * E^(1/k),          E ~ Exp(1)             # months until churn without an offer
    T1 = exp(mu(x) + delta(x)) * E^(1/k)                        # same customer WITH the retention offer
    delta > 0 : persuadable (price-sensitive)    delta < 0 : 'sleeping dog' (satisfied customers irritated by the offer)
Latent variables (satisfaction, price sensitivity) are never given to models; only noisy proxies are observed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class SimConfig:
    horizon: int = 24                 # months observed / CLV horizon
    margin_rate: float = 0.35
    monthly_discount: float = 0.01
    offer_cost: float = 4.0           # d  (e.g. a discount worth $4)
    contact_cost: float = 0.5         # c
    treat_frac: float = 0.5           # share randomly given the offer in the historical campaign
    shape: float = 1.2                # Weibull shape k


@dataclass
class SimData:
    X: pd.DataFrame
    treat: np.ndarray
    duration: np.ndarray              # observed months (1..horizon)
    event: np.ndarray                 # 1 = churned within horizon
    margin: np.ndarray                # monthly margin $
    T0: np.ndarray; T1: np.ndarray    # true (latent) churn times in months
    V0: np.ndarray; V1: np.ndarray    # realised 24-month discounted value without / with offer
    cfg: SimConfig = field(default_factory=SimConfig)

    @property
    def true_gain(self): return self.V1 - self.V0          # realised incremental value, before costs


def _sig(x): return 1 / (1 + np.exp(-x))


def realised_value(T, margin, cfg: SimConfig):
    m = np.minimum(np.ceil(T), cfg.horizon); d = 1 / (1 + cfg.monthly_discount)
    return margin * (1 - d ** m) / (1 - d)


def simulate(n: int, seed: int = 0, cfg: SimConfig | None = None, shift: float = 0.0) -> SimData:
    """shift > 0 simulates a later, drifted population (more price-sensitive, newer customers)."""
    cfg = cfg or SimConfig(); r = np.random.default_rng(seed)
    sat = r.normal(0, 1, n); ps = r.normal(shift, 1, n)
    plan = np.where(r.random(n) < _sig(0.6 * ps - 0.2), 0, np.where(r.random(n) < 0.5, 1, 2))
    price = np.array([10., 15., 22.])[plan]; revenue = price * (1 + 0.08 * r.normal(size=n))
    annual = r.random(n) < _sig(-0.5 - 0.3 * ps); auto = r.random(n) < _sig(0.3 + 0.3 * sat)
    tickets = r.poisson(np.exp(0.3 - 0.3 * sat)); disc_hist = r.poisson(np.exp(-0.3 + 0.6 * ps))
    usage = np.exp(2.5 + 0.35 * sat + 0.2 * r.normal(size=n)); trend = 0.3 * sat + 0.8 * r.normal(size=n)
    nps = np.clip(np.round(7 + 1.5 * sat + 1.5 * r.normal(size=n)), 0, 10)
    tenure = np.minimum(r.exponential(20 / (1 + shift * 0.5), n), 72).astype(int)
    pay = r.choice(["card", "bank", "wallet", "voucher"], n, p=[.45, .25, .2, .1]); region = r.choice(list("ABCDEF"), n)
    device = r.choice(["mobile", "tv", "web", "tablet"], n, p=[.45, .3, .2, .05]); age = r.integers(18, 76, n)
    mu = (3.1 + 0.45 * sat + 0.5 * annual + 0.25 * auto - 0.06 * np.minimum(tickets, 8) + 0.35 * trend - 0.45 * ps + 0.008 * tenure
          + 0.1 * (plan == 2) + np.select([pay == "card", pay == "wallet"], [0.1, -0.1], 0.0) + 0.05 * (region == "A"))
    delta = 0.6 * _sig(3 * ps) - 0.35 * (sat > 0.8)
    E = r.exponential(1.0, n) ** (1 / cfg.shape)
    T0, T1 = np.exp(mu) * E, np.exp(mu + delta) * E
    treat = r.random(n) < cfg.treat_frac; Tobs = np.where(treat, T1, T0)
    duration = np.minimum(np.ceil(Tobs), cfg.horizon).astype(int).clip(1); event = (Tobs <= cfg.horizon).astype(int)
    margin = revenue * cfg.margin_rate
    X = pd.DataFrame(dict(age=age, tenure_months=tenure, plan=np.array(["basic", "standard", "premium"])[plan], monthly_revenue=revenue.round(2),
                          usage_hours=usage.round(2), usage_trend=trend.round(3), support_tickets=tickets, nps=nps, discount_history=disc_hist,
                          auto_renew=auto.astype(int), contract=np.where(annual, "annual", "monthly"), payment=pay, region=region, device=device))
    return SimData(X, treat, duration, event, margin, T0, T1, realised_value(T0, margin, cfg), realised_value(T1, margin, cfg), cfg)
