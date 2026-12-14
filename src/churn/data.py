"""Dataset loaders for three public churn benchmarks + synthetic generators (tests only).

Datasets
--------
telco : IBM Telco Customer Churn (7,043 rows)           -> data/raw/telco.csv
bank  : Kaggle "Churn_Modelling" bank churn (10,000)    -> data/raw/bank.csv
orange: BigML/Orange telecom churn 80+20 split (3,333)  -> data/raw/orange_train.csv, orange_test.csv

CLV assumption
--------------
None of these datasets contains true customer lifetime value. For each dataset we define a
*revenue proxy* from observed columns and rescale it so that mean CLV == ``TARGET_MEAN_CLV``.
This keeps profit numbers comparable across datasets and keeps cost parameters (offer cost,
contact cost) on one scale. This is an ASSUMPTION and must be stated in the paper; the
sensitivity analysis (experiments/run_sensitivity.py) tests robustness to it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TARGET_MEAN_CLV = 200.0


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    clv: np.ndarray
    sensitive: pd.DataFrame
    shift_col: str                    # numeric column used by the drift simulator
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- specs
def _telco_proxy(df): return df["MonthlyCharges"].astype(float)
def _bank_proxy(df): return 0.02 * df["Balance"] + 100.0 * df["NumOfProducts"] + 0.005 * df["EstimatedSalary"]
def _orange_proxy(df):
    return df[["Total day charge", "Total eve charge", "Total night charge", "Total intl charge"]].sum(axis=1)


def _c2c_proxy(df): return df["Revenue"].fillna(df["Revenue"].median()).clip(lower=1.0)
def _kkbox_proxy(df): return df["avg_list_price"].fillna(df["avg_list_price"].median()).clip(lower=1.0)


SPECS: dict[str, dict] = {
    "telco": dict(drop=["customerID"], target="Churn", positive="Yes",
                  sensitive=["gender", "SeniorCitizen"], proxy=_telco_proxy, shift_col="MonthlyCharges"),
    "bank": dict(drop=["RowNumber", "CustomerId", "Surname"], target="Exited", positive=1,
                 sensitive=["Gender", "Geography"], proxy=_bank_proxy, shift_col="Age"),
    "cell2cell": dict(drop=["Customer", "Sample"], target="Churn", positive=1, sensitive=[], proxy=_c2c_proxy, shift_col="Eqpdays"),
    "kkbox": dict(drop=["msno"], target="is_churn", positive=1, sensitive=["gender"], proxy=_kkbox_proxy, shift_col="days_since_last_tx"),
    "orange": dict(drop=[], target="Churn", positive=True,
                   sensitive=[], proxy=_orange_proxy, shift_col="Customer service calls"),
}


def clv_from_proxy(proxy: pd.Series | np.ndarray, scale: float | None = None) -> tuple[np.ndarray, float]:
    """Return (clv, scale). ``scale`` = mean(proxy) is stored with a trained model so that
    serving-time CLV is computed on the same scale as training."""
    proxy = np.asarray(proxy, dtype=float)
    scale = float(np.nanmean(proxy)) if scale is None else scale
    return np.clip(proxy / scale * TARGET_MEAN_CLV, 1.0, None), scale


# ----------------------------------------------------------------------------- loading
def _read_raw(name: str) -> pd.DataFrame:
    if name == "telco":
        df = pd.read_csv(RAW_DIR / "telco.csv")
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        return df
    if name == "bank":
        return pd.read_csv(RAW_DIR / "bank.csv")
    if name == "cell2cell":   # CV benchmark uses the NATURAL-rate holdout (Sample==0, 1.96% churn); see load_cell2cell_protocol for the oversampled part
        df = pd.read_csv(RAW_DIR / "cell2cell.csv", low_memory=False); return df[df["Sample"] == 0].reset_index(drop=True)
    if name == "kkbox":      # built by: python scripts/build_kkbox.py --data-dir <kaggle dir> --cutoff YYYY-MM-DD
        return pd.read_parquet(RAW_DIR / "kkbox_features.parquet")
    if name == "orange":
        a, b = RAW_DIR / "orange_train.csv", RAW_DIR / "orange_test.csv"
        df = pd.concat([pd.read_csv(a), pd.read_csv(b)], ignore_index=True)
        return df
    raise KeyError(name)


def load_dataset(name: str, synthetic: bool = False, n_synth: int = 3000, seed: int = 0) -> Dataset:
    spec = SPECS[name]
    df = make_synthetic(name, n_synth, seed) if synthetic else _read_raw(name)
    return build_dataset(name, df)


def build_dataset(name: str, df: pd.DataFrame, clv_scale: float | None = None) -> Dataset:
    spec = SPECS[name]
    df = df.copy()
    y = (df[spec["target"]] == spec["positive"]).astype(int).to_numpy()
    clv, scale = clv_from_proxy(spec["proxy"](df), clv_scale)
    sens = df[spec["sensitive"]].copy() if spec["sensitive"] else pd.DataFrame(index=df.index)
    X = df.drop(columns=[spec["target"], *[c for c in spec["drop"] if c in df.columns]])
    return Dataset(name, X.reset_index(drop=True), y, clv, sens.reset_index(drop=True),
                   spec["shift_col"], meta={"clv_scale": scale, "n": len(df), "churn_rate": float(y.mean())})


def load_cell2cell_protocol():
    """Real deployment protocol of the Cell2Cell release: train on the 40,000 OVERSAMPLED rows (50% churn), test on the 31,047-row
    NATURAL holdout (1.96% churn). Returns (train_ds, test_ds, pi_train, pi_test). CLV scale is fixed on the natural population."""
    df = pd.read_csv(RAW_DIR / "cell2cell.csv", low_memory=False); nat, bal = df[df["Sample"] == 0], df[df["Sample"] > 0]
    scale = float(np.nanmean(SPECS["cell2cell"]["proxy"](nat)))
    tr, te = build_dataset("cell2cell", bal.reset_index(drop=True), scale), build_dataset("cell2cell", nat.reset_index(drop=True), scale)
    return tr, te, float(tr.y.mean()), float(te.y.mean())


def prepare_features(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Raw serving record(s) -> model features (drop ids / target if present)."""
    spec = SPECS[name]
    return df.drop(columns=[c for c in [*spec["drop"], spec["target"]] if c in df.columns]).reset_index(drop=True)


def id_column(name: str) -> str | None:
    return {"telco": "customerID", "bank": "CustomerId"}.get(name)


def list_available() -> list[str]:
    out = []
    for n in SPECS:
        files = {"telco": ["telco.csv"], "bank": ["bank.csv"], "orange": ["orange_train.csv", "orange_test.csv"], "kkbox": ["kkbox_features.parquet"], "cell2cell": ["cell2cell.csv"]}[n]
        if all((RAW_DIR / f).exists() for f in files):
            out.append(n)
    return out


# ----------------------------------------------------------------------------- synthetic (TESTS ONLY)
def make_synthetic(name: str, n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Schema-compatible synthetic data. NEVER use for reported results."""
    r = np.random.default_rng(seed)
    if name == "telco":
        tenure = r.integers(0, 73, n); monthly = r.normal(65, 30, n).clip(18, 120)
        contract = r.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .21, .24])
        internet = r.choice(["DSL", "Fiber optic", "No"], n, p=[.34, .44, .22])
        support = r.choice(["Yes", "No", "No internet service"], n)
        logit = -1.0 + 1.3 * (contract == "Month-to-month") - 0.03 * tenure + 0.012 * monthly + 0.5 * (support == "No")
        churn = r.random(n) < 1 / (1 + np.exp(-logit))
        return pd.DataFrame(dict(customerID=[f"C{i}" for i in range(n)], gender=r.choice(["Male", "Female"], n),
            SeniorCitizen=r.choice([0, 1], n, p=[.84, .16]), Partner=r.choice(["Yes", "No"], n), Dependents=r.choice(["Yes", "No"], n),
            tenure=tenure, PhoneService=r.choice(["Yes", "No"], n), InternetService=internet, TechSupport=support,
            Contract=contract, PaperlessBilling=r.choice(["Yes", "No"], n), PaymentMethod=r.choice(["Electronic check", "Mailed check", "Credit card (automatic)", "Bank transfer (automatic)"], n),
            MonthlyCharges=monthly, TotalCharges=monthly * tenure + r.normal(0, 20, n), Churn=np.where(churn, "Yes", "No")))
    if name == "bank":
        age = r.integers(18, 80, n); bal = np.where(r.random(n) < .3, 0, r.normal(100000, 40000, n)).clip(0)
        prods = r.choice([1, 2, 3, 4], n, p=[.5, .46, .03, .01]); active = r.choice([0, 1], n)
        logit = -3 + 0.045 * age - 1.0 * active + 0.6 * (prods >= 3) + 0.000004 * bal
        churn = r.random(n) < 1 / (1 + np.exp(-logit))
        return pd.DataFrame(dict(RowNumber=range(n), CustomerId=range(n), Surname="x", CreditScore=r.normal(650, 90, n).clip(350, 850),
            Geography=r.choice(["France", "Spain", "Germany"], n), Gender=r.choice(["Male", "Female"], n), Age=age,
            Tenure=r.integers(0, 11, n), Balance=bal, NumOfProducts=prods, HasCrCard=r.choice([0, 1], n), IsActiveMember=active,
            EstimatedSalary=r.normal(100000, 50000, n).clip(0), Exited=churn.astype(int)))
    if name == "orange":
        calls = r.poisson(1.5, n); intl = r.choice(["Yes", "No"], n, p=[.1, .9])
        cols = {}
        for k in ["day", "eve", "night", "intl"]:
            m = r.normal(180, 50, n).clip(0); cols[f"Total {k} minutes"] = m; cols[f"Total {k} calls"] = r.integers(40, 160, n); cols[f"Total {k} charge"] = m * .085
        logit = -2.6 + 0.5 * calls + 1.5 * (intl == "Yes") + 0.004 * (cols["Total day minutes"] - 180)
        churn = r.random(n) < 1 / (1 + np.exp(-logit))
        return pd.DataFrame({"State": r.choice(list("ABCDEFGH"), n), "Account length": r.integers(1, 240, n), "Area code": r.choice([408, 415, 510], n),
            "International plan": intl, "Voice mail plan": r.choice(["Yes", "No"], n), "Number vmail messages": r.integers(0, 50, n),
            **cols, "Customer service calls": calls, "Churn": churn})
    raise KeyError(name)
