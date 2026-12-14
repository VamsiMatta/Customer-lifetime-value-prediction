"""Discrete-time hazard model (LightGBM) -> survival curve -> customer lifetime value (CLV).

Idea
----
Time is cut into months. For every customer-month we ask: "given the customer is still active at the start of
month t, do they leave during month t?"  That probability is the *hazard* h(t).  Chaining hazards gives the survival curve

        S(k) = P(customer still active after k months) = prod_{j<=k} (1 - h(j))

and CLV is the expected discounted margin the customer will still generate:

        CLV = margin * sum_{k=1..H}  S(k-1) * disc^(k-1)          (pays month k only if alive at its start)

A gradient-boosted classifier on the expanded "person-period" table learns h(t | x) with censoring handled naturally
(customers who have not left contribute only 'stayed' rows).  This scales to millions of rows and captures non-linearities.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier


class HazardModel:
    def __init__(self, n_estimators: int = 250, learning_rate: float = 0.06, num_leaves: int = 31, min_child_samples: int = 200,
                 max_train_customers: int | None = 60_000, seed: int = 0, n_jobs: int = 4):
        self.kw = dict(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves, min_child_samples=min_child_samples,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=n_jobs)
        self.max_train_customers, self.seed = max_train_customers, seed

    # ------------------------------------------------------------------ encoding
    def _fit_encoder(self, X: pd.DataFrame):
        self.cols_ = list(X.columns)
        self.cat_cols_ = [c for c in self.cols_ if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
        self.cats_ = {c: {v: i for i, v in enumerate(sorted(X[c].astype(str).unique()))} for c in self.cat_cols_}

    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), len(self.cols_)), dtype=np.float32)
        for j, c in enumerate(self.cols_):
            if c in self.cats_: out[:, j] = X[c].astype(str).map(self.cats_[c]).fillna(-1).to_numpy(np.float32)
            else: out[:, j] = pd.to_numeric(X[c], errors="coerce").to_numpy(np.float32)
        return out

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, duration, event):
        """duration: months observed (>=1); event: 1 = left in that month, 0 = still active (censored)."""
        duration, event = np.asarray(duration).astype(int), np.asarray(event).astype(int)
        duration = np.maximum(duration, 1)
        rng = np.random.default_rng(self.seed)
        if self.max_train_customers and len(X) > self.max_train_customers:
            sel = np.sort(rng.choice(len(X), self.max_train_customers, replace=False)); X, duration, event = X.iloc[sel], duration[sel], event[sel]
        self._fit_encoder(X); M = self._encode(X)
        rows = np.repeat(np.arange(len(X)), duration)
        starts = np.cumsum(duration) - duration
        t = np.arange(duration.sum()) - np.repeat(starts, duration) + 1
        y = ((t == np.repeat(duration, duration)) & (np.repeat(event, duration) == 1)).astype(int)
        A = np.column_stack([M[rows], t.astype(np.float32)])
        cat_idx = [self.cols_.index(c) for c in self.cat_cols_]
        self.model_ = LGBMClassifier(**self.kw).fit(A, y, categorical_feature=cat_idx or "auto")
        self.n_rows_, self.n_customers_ = len(y), len(X)
        return self

    # ------------------------------------------------------------------ predict
    def hazards(self, X: pd.DataFrame, start: int | np.ndarray = 0, horizon: int = 24, chunk: int = 20_000) -> np.ndarray:
        """h[i, k-1] = P(leave in month start_i+k | active before). start = months already lived (tenure) on the model's time axis."""
        start = np.broadcast_to(np.asarray(start), (len(X),)).astype(np.float32)
        M = self._encode(X[self.cols_]); H = np.empty((len(X), horizon), dtype=np.float32)
        ks = np.arange(1, horizon + 1, dtype=np.float32)
        for a in range(0, len(X), chunk):
            b = min(a + chunk, len(X)); m = M[a:b]
            A = np.column_stack([np.repeat(m, horizon, axis=0), (start[a:b, None] + ks[None, :]).ravel()])
            H[a:b] = self.model_.predict_proba(A)[:, 1].reshape(b - a, horizon)
        return H

    def survival(self, X, start=0, horizon: int = 24) -> np.ndarray:
        """S[i, k] for k = 0..horizon (S[:,0] = 1)."""
        h = self.hazards(X, start, horizon)
        return np.concatenate([np.ones((len(h), 1), np.float32), np.cumprod(1 - h, axis=1)], axis=1)

    def clv(self, X, margin, start=0, horizon: int = 24, monthly_discount: float = 0.01, return_survival: bool = False):
        S = self.survival(X, start, horizon)
        disc = (1 + monthly_discount) ** -np.arange(horizon)
        v = np.asarray(margin, float) * (S[:, :horizon] * disc[None, :]).sum(axis=1)
        return (v, S) if return_survival else v

    def expected_months(self, X, start=0, horizon: int = 24) -> np.ndarray:
        return self.survival(X, start, horizon)[:, :horizon].sum(axis=1)

    def churn_prob_within(self, X, months: int = 12, start=0) -> np.ndarray:
        return 1 - self.survival(X, start, months)[:, months]


# ---------------------------------------------------------------------- evaluation helpers
def concordance(duration, event, risk_score) -> float:
    from lifelines.utils import concordance_index
    return float(concordance_index(duration, -np.asarray(risk_score), event))


def survival_calibration(model: HazardModel, X, duration, event, months=(6, 12, 24)) -> pd.DataFrame:
    """Mean predicted S(t) vs Kaplan-Meier estimate on the same (held-out) customers."""
    from lifelines import KaplanMeierFitter
    km = KaplanMeierFitter().fit(duration, event); S = model.survival(X, 0, max(months)); rows = []
    for m in months:
        rows.append(dict(month=m, predicted=float(S[:, m].mean()), kaplan_meier=float(km.survival_function_at_times(m).iloc[0])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- production wiring (real Telco-style data)
SURVIVAL_SPECS = {
    # time axis = months since sign-up (tenure). tenure/TotalCharges are the clock itself -> excluded as covariates.
    "telco": dict(time_col="tenure", exclude=["tenure", "TotalCharges"], revenue_col="MonthlyCharges", margin_rate=0.30, horizon=24, discount=0.01),
}


def train_production_survival(ds, dataset: str, seed: int = 0, **kw) -> dict:
    spec = SURVIVAL_SPECS[dataset]
    feats = [c for c in ds.X.columns if c not in spec["exclude"]]
    dur = ds.X[spec["time_col"]].fillna(1).clip(lower=1).to_numpy()
    m = HazardModel(max_train_customers=None, seed=seed, **kw).fit(ds.X[feats], dur, ds.y)
    return dict(model=m, dataset=dataset, features=feats, **spec, n_rows=m.n_rows_)


def clv_for(sv: dict, X: pd.DataFrame):
    """Remaining-lifetime value (next `horizon` months) for ACTIVE customers: conditional on having survived `tenure` months."""
    start = X[sv["time_col"]].fillna(0).clip(lower=0).to_numpy()
    margin = X[sv["revenue_col"]].to_numpy(float) * sv["margin_rate"]
    v, S = sv["model"].clv(X[sv["features"]], margin, start=start, horizon=sv["horizon"], monthly_discount=sv["discount"], return_survival=True)
    return v, S, margin
