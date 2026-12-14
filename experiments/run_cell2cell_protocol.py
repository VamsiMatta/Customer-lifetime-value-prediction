"""Real deployment protocol of Cell2Cell: train on the 40,000 OVERSAMPLED customers (50% churn), deploy on the 31,047-customer
NATURAL holdout (1.96% churn). A model trained on balanced data over-predicts churn ~25x; this checks whether prior-shift correction
fixes the profit decisions. Strategies are applied to the natural holdout and scored with real outcomes."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.calibration import Calibrator, expected_calibration_error, prior_shift
from churn.data import load_cell2cell_protocol
from churn.models import make_pipeline
from churn.profit import CostParams, bayes_threshold, best_global_threshold, oracle_profit, realized_profit

R = Path(__file__).resolve().parents[1] / "results"; P = CostParams(); tr, te, pi_tr, pi_te = load_cell2cell_protocol(); rows = []
print(f"train {len(tr.y):,} (churn {pi_tr:.3f}) -> deploy on natural {len(te.y):,} (churn {pi_te:.4f})")
for model in ["LR", "RF", "XGB", "LGBM"]:
    for seed in range(5):
        fit, val = train_test_split(np.arange(len(tr.y)), test_size=0.25, stratify=tr.y, random_state=seed)
        pipe = make_pipeline(model, tr.X.iloc[fit], seed).fit(tr.X.iloc[fit], tr.y[fit]); pv, pt = (pipe.predict_proba(tr.X.iloc[val])[:, 1], pipe.predict_proba(te.X)[:, 1])
        cal = Calibrator().fit(pv, tr.y[val]); pt_bal = cal.transform(pt); pt_nat = prior_shift(pt_bal, pi_tr, pi_te); thr = bayes_threshold(te.clv, P); orc = oracle_profit(te.y, te.clv, P)
        t_f1 = best_global_threshold(tr.y[val], pv, tr.clv[val], P, "f1"); t_pr = best_global_threshold(tr.y[val], pv, tr.clv[val], P, "profit")
        strat = {"S1 raw>=0.5 (naive)": pt >= 0.5, "S2 F1 threshold (balanced val)": pt >= t_f1, "S3 profit threshold tuned on BALANCED val": pt >= t_pr,
                 "S4a Bayes, calibrated on balanced data (no prior shift)": pt_bal > thr, "S4b Bayes + prior-shift correction (proposed)": pt_nat > thr}
        for k, m in strat.items(): rows.append(dict(model=model, seed=seed, strategy=k, profit=realized_profit(te.y, m, te.clv, P), pct_oracle=100 * realized_profit(te.y, m, te.clv, P) / orc, targeted_pct=100 * m.mean()))
        rows.append(dict(model=model, seed=seed, strategy="_diag", profit=np.nan, pct_oracle=np.nan, targeted_pct=np.nan, auc=roc_auc_score(te.y, pt), ece_balanced=expected_calibration_error(te.y, pt_bal), ece_shifted=expected_calibration_error(te.y, pt_nat), mean_p_bal=pt_bal.mean(), mean_p_shift=pt_nat.mean()))
d = pd.DataFrame(rows); diag = d[d.strategy == "_diag"].groupby("model")[["auc", "ece_balanced", "ece_shifted", "mean_p_bal", "mean_p_shift"]].mean().round(4)
s = d[d.strategy != "_diag"].groupby(["model", "strategy"])[["profit", "pct_oracle", "targeted_pct"]].agg(["mean", "std"]).round(2); d.to_csv(R / "cell2cell_protocol.csv", index=False)
print(f"\nnatural churn rate {pi_te:.4f}; oracle profit/customer {orc:.3f}\n\nDIAGNOSTICS (mean over 5 seeds)\n", diag.to_string()); print("\nPROFIT on natural holdout (mean, sd over 5 seeds)"); print(s.to_string())
