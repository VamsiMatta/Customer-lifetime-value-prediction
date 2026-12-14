"""Population Stability Index (PSI) drift detection on raw features (no labels needed)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

_EPS = 1e-4


def psi_numeric(ref, cur, bins: int = 10) -> float:
    ref, cur = pd.Series(ref).dropna().to_numpy(float), pd.Series(cur).dropna().to_numpy(float)
    if len(ref) == 0 or len(cur) == 0: return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3: return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref); c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, _EPS, None), np.clip(c, _EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref, cur) -> float:
    r = pd.Series(ref).astype(str).value_counts(normalize=True); c = pd.Series(cur).astype(str).value_counts(normalize=True)
    cats = r.index.union(c.index)
    r, c = r.reindex(cats, fill_value=0).clip(lower=_EPS), c.reindex(cats, fill_value=0).clip(lower=_EPS)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_psi(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.Series:
    out = {}
    for col in ref.columns:
        if col not in cur.columns: continue
        numeric = pd.api.types.is_numeric_dtype(ref[col]) and not pd.api.types.is_bool_dtype(ref[col])
        out[col] = psi_numeric(ref[col], cur[col]) if numeric and ref[col].nunique() > 10 else psi_categorical(ref[col], cur[col])
    return pd.Series(out)


@dataclass
class DriftReport:
    psi: pd.Series
    max_psi: float
    mean_psi: float
    top_features: list
    triggered: bool

    def summary(self) -> dict:
        return dict(max_psi=self.max_psi, mean_psi=self.mean_psi, triggered=self.triggered,
                    top_features=[(k, round(float(v), 4)) for k, v in self.psi.nlargest(3).items()])


def detect_drift(ref: pd.DataFrame, cur: pd.DataFrame, psi_alert: float = 0.25) -> DriftReport:
    psi = feature_psi(ref, cur)
    return DriftReport(psi, float(psi.max()), float(psi.mean()), list(psi.nlargest(3).index), bool(psi.max() >= psi_alert))
