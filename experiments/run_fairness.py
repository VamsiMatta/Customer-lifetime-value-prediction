"""Audit the proposed S4 decision rule across sensitive attributes (uses stored predictions)."""
import sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.evaluation import decide
from churn.fairness import audit, gaps
from churn.profit import CostParams

R = Path(__file__).resolve().parents[1] / "results"; params = CostParams(); out = []
for f in sorted(R.glob("preds_*.joblib")):
    blob = joblib.load(f); sens = blob["sensitive"]
    if sens.shape[1] == 0: continue
    for model in ["XGB", "LR"]:
        recs = [r for r in blob["records"] if r["model"] == model]
        for attr in sens.columns:
            tbls = []
            for r in recs:
                tgt = decide("S4_bayes_clv", r["val"], r["test"], params)
                tbls.append(audit(r["test"]["y"], tgt, sens[attr].iloc[r["test_idx"]].reset_index(drop=True), r["test"]["clv"], params))
            t = pd.concat(tbls).groupby("group").mean(numeric_only=True).reset_index(); t.insert(0, "attribute", attr); t.insert(0, "model", model)
            t.insert(0, "dataset", f.stem.replace("preds_", "")); out.append(t); print(t.round(3).to_string(index=False), "\n gaps:", {k: round(v, 3) for k, v in gaps(t).items()}, "\n")
if out: pd.concat(out).to_csv(R / "fairness_audit.csv", index=False)
