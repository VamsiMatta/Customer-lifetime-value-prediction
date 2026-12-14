"""Group-wise audit of retention decisions (who gets the offer) and error rates."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .profit import CostParams, realized_profit


def audit(y, target, groups: pd.Series, clv, params: CostParams) -> pd.DataFrame:
    y, target, clv = np.asarray(y), np.asarray(target, bool), np.asarray(clv)
    rows = []
    for g in pd.unique(groups):
        m = np.asarray(groups == g)
        pos, neg = (y[m] == 1), (y[m] == 0)
        rows.append(dict(group=g, n=int(m.sum()), churn_rate=y[m].mean(), target_rate=target[m].mean(),
                         tpr=target[m][pos].mean() if pos.any() else np.nan, fpr=target[m][neg].mean() if neg.any() else np.nan,
                         profit_per_customer=realized_profit(y[m], target[m], clv[m], params)))
    return pd.DataFrame(rows)


def gaps(tbl: pd.DataFrame) -> dict:
    return dict(demographic_parity_gap=float(tbl.target_rate.max() - tbl.target_rate.min()),
                equal_opportunity_gap=float(tbl.tpr.max() - tbl.tpr.min()),
                fpr_gap=float(tbl.fpr.max() - tbl.fpr.min()))
