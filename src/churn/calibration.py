"""Post-hoc probability calibration fitted on a held-out validation split."""
from __future__ import annotations
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPS = 1e-6


class Calibrator:
    """Isotonic regression when enough validation data (>=1000), Platt scaling otherwise."""

    def __init__(self, method: str = "auto"):
        self.method = method

    def fit(self, p, y):
        p, y = np.asarray(p, float), np.asarray(y, int)
        m = self.method if self.method != "auto" else ("isotonic" if len(y) >= 1000 else "platt")
        self.method_ = m
        if m == "isotonic":
            self.cal_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        else:
            self.cal_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p)[:, None], y)
        return self

    @staticmethod
    def _logit(p):
        p = np.clip(p, _EPS, 1 - _EPS)
        return np.log(p / (1 - p))

    def transform(self, p):
        p = np.asarray(p, float)
        if self.method_ == "isotonic":
            return np.clip(self.cal_.predict(p), 0.0, 1.0)
        return self.cal_.predict_proba(self._logit(p)[:, None])[:, 1]


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def prior_shift(p, pi_train: float, pi_target: float):
    """Correct probabilities learned on a re-sampled (e.g. 50/50) training set to the true base rate (Saerens et al. / Elkan 2001):
    odds_target = odds_model * [pi_target/(1-pi_target)] / [pi_train/(1-pi_train)]."""
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    odds = p / (1 - p) * (pi_target / (1 - pi_target)) / (pi_train / (1 - pi_train))
    return odds / (1 + odds)
