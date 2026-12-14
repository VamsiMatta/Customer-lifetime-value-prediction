"""Model bundle (pipeline + calibrator + metadata), training, and champion/challenger gating."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from .calibration import Calibrator
from .models import make_pipeline
from .profit import CostParams, bayes_threshold, oracle_profit, realized_profit


@dataclass
class ModelBundle:
    pipeline: object
    calibrator: Calibrator
    model_name: str
    dataset: str = ""
    clv_scale: float = 1.0
    params: CostParams = field(default_factory=CostParams)
    reference: pd.DataFrame | None = None     # training features, for PSI drift checks
    val_auc: float = float("nan")
    version: str = ""
    created_at: str = ""
    metrics: dict = field(default_factory=dict)

    def predict(self, X: pd.DataFrame):
        p_raw = self.pipeline.predict_proba(X)[:, 1]
        return p_raw, self.calibrator.transform(p_raw)


def train_bundle(X: pd.DataFrame, y, model_name: str = "XGB", seed: int = 0, val_frac: float = 0.25,
                 max_reference: int = 2000) -> ModelBundle:
    y = np.asarray(y)
    strat = y if min(np.bincount(y, minlength=2)) >= 2 else None
    fit, val = train_test_split(np.arange(len(y)), test_size=val_frac, stratify=strat, random_state=seed)
    pipe = make_pipeline(model_name, X.iloc[fit], seed).fit(X.iloc[fit], y[fit])
    p_val = pipe.predict_proba(X.iloc[val])[:, 1]
    cal = Calibrator().fit(p_val, y[val])
    try: auc = roc_auc_score(y[val], p_val)
    except ValueError: auc = float("nan")
    ref = X.sample(min(len(X), max_reference), random_state=seed).reset_index(drop=True)
    return ModelBundle(pipe, cal, model_name, reference=ref, val_auc=auc,
                       created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def decide_targets(bundle: ModelBundle, X: pd.DataFrame, clv, params: CostParams | None = None):
    """Proposed decision rule: calibrated p > customer-specific Bayes threshold."""
    params = params or bundle.params
    p_raw, p_cal = bundle.predict(X)
    thr = bayes_threshold(clv, params)
    return p_raw, p_cal, thr, p_cal > thr


def evaluate_bundle(bundle: ModelBundle, X, y, clv, params: CostParams | None = None) -> dict:
    params = params or bundle.params
    y = np.asarray(y)
    p_raw, p_cal, thr, tgt = decide_targets(bundle, X, clv, params)
    prof = realized_profit(y, tgt, clv, params)
    orc = oracle_profit(y, clv, params)
    try: auc = float(roc_auc_score(y, p_raw))
    except ValueError: auc = float("nan")
    return dict(auc=auc, profit=prof, profit_pct_oracle=100 * prof / orc if orc else float("nan"), targeted=float(tgt.mean()))


def should_promote(champion: ModelBundle, challenger: ModelBundle, X, y, clv, params: CostParams | None = None,
                   min_gain: float = 0.0):
    """Champion/challenger gate on a labelled, *time-ordered hold-out the challenger never trained on*."""
    c = evaluate_bundle(champion, X, y, clv, params)
    n = evaluate_bundle(challenger, X, y, clv, params)
    return (n["profit"] - c["profit"]) > min_gain, dict(champion=c, challenger=n)
