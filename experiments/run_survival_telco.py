"""Real-data validation of the survival model on Telco (tenure = duration, Churn = event), 5-fold CV.
Compares the discrete-time LightGBM hazard model with a classical Cox proportional-hazards baseline (lifelines)."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.data import load_dataset
from churn.survival import HazardModel, concordance, survival_calibration

R = Path(__file__).resolve().parents[1] / "results"; ds = load_dataset("telco"); X = ds.X
dur = X["tenure"].clip(lower=1).to_numpy(); ev = ds.y; F = X.drop(columns=["tenure", "TotalCharges"]); rows, cals = [], []
for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(F, ev)):
    m = HazardModel(n_estimators=200, min_child_samples=100, max_train_customers=None, n_jobs=4).fit(F.iloc[tr], dur[tr], ev[tr])
    c_h = concordance(dur[te], ev[te], -m.expected_months(F.iloc[te], 0, 72))
    D = pd.get_dummies(F, drop_first=True).astype(float); Dtr = D.iloc[tr].assign(T=dur[tr], E=ev[tr])
    cox = CoxPHFitter(penalizer=0.01).fit(Dtr, "T", "E"); c_c = concordance(dur[te], ev[te], cox.predict_partial_hazard(D.iloc[te]).to_numpy())
    rows.append(dict(fold=k, c_index_lgbm_hazard=c_h, c_index_cox=c_c)); cals.append(survival_calibration(m, F.iloc[te], dur[te], ev[te], (6, 12, 24, 36)).assign(fold=k))
r = pd.DataFrame(rows); r.to_csv(R / "survival_telco_cv.csv", index=False); print(r.round(4).to_string(index=False)); print("\nmean C-index:", r[["c_index_lgbm_hazard", "c_index_cox"]].mean().round(4).to_dict())
cal = pd.concat(cals).groupby("month")[["predicted", "kaplan_meier"]].mean().round(3); cal.to_csv(R / "survival_telco_calibration.csv"); print("\nsurvival calibration (mean predicted vs Kaplan-Meier):\n", cal)
