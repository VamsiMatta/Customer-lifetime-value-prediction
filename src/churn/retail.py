"""Real transaction data -> customer-snapshot panel (UCI Online Retail).

For each snapshot date T (monthly) and every customer who bought before T:
  FEATURES  use ONLY transactions strictly before T       (recency, frequency, monetary, trend, purchase-gap, returns ...)
  LABELS    use ONLY transactions in [T, T+horizon)       churn = no purchase in the window; future_revenue = REAL spend in the window
Forward-chaining evaluation must also respect label availability: a snapshot T can be used for training at date S only if T + horizon <= S.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "online_retail.csv"
FEATURES = ["recency_days", "tenure_days", "frequency", "monetary_total", "avg_basket", "items_per_basket", "n_products", "mean_gap_days",
            "gap_ratio", "spend_90d", "spend_prev_90d", "spend_trend", "invoices_90d", "return_share", "uk"]


def load_transactions(path: Path | str = RAW) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="latin1", low_memory=False).dropna(subset=["CustomerID"]).copy()
    d["date"] = pd.to_datetime(d["InvoiceDate"], format="%m/%d/%Y %H:%M"); d["CustomerID"] = d["CustomerID"].astype(int)
    d["cancel"] = d["InvoiceNo"].astype(str).str.startswith("C")
    d["sale"] = (~d["cancel"]) & (d["Quantity"] > 0) & (d["UnitPrice"] > 0)
    d["rev"] = d["Quantity"] * d["UnitPrice"]
    return d[["InvoiceNo", "StockCode", "Quantity", "UnitPrice", "CustomerID", "Country", "date", "cancel", "sale", "rev"]]


def build_snapshot(tx: pd.DataFrame, cutoff, horizon: int = 90) -> pd.DataFrame:
    T = pd.Timestamp(cutoff); H = pd.Timedelta(days=horizon)
    past, fut = tx[tx["date"] < T], tx[(tx["date"] >= T) & (tx["date"] < T + H)]
    sales = past[past["sale"]]
    inv = sales.groupby(["CustomerID", "InvoiceNo"]).agg(date=("date", "min"), rev=("rev", "sum"), items=("Quantity", "sum")).reset_index()
    gi = inv.groupby("CustomerID"); f = pd.DataFrame({"first": gi["date"].min(), "last": gi["date"].max(), "frequency": gi.size(), "monetary_total": gi["rev"].sum(),
                                                       "items_per_basket": gi["items"].mean()})
    f["avg_basket"] = f.monetary_total / f.frequency; f["recency_days"] = (T - f["last"]).dt.total_seconds() / 86400; f["tenure_days"] = (T - f["first"]).dt.total_seconds() / 86400
    f["n_products"] = sales.groupby("CustomerID")["StockCode"].nunique()
    span = (f["last"] - f["first"]).dt.total_seconds() / 86400; f["mean_gap_days"] = np.where(f.frequency > 1, span / (f.frequency - 1).clip(lower=1), np.nan)
    f["mean_gap_days"] = f["mean_gap_days"].clip(lower=0.5)              # invoices sharing a timestamp would give a zero gap
    f["gap_ratio"] = (f.recency_days / f.mean_gap_days).replace([np.inf, -np.inf], np.nan)
    r90 = inv[inv["date"] >= T - pd.Timedelta(days=90)].groupby("CustomerID"); rp = inv[(inv["date"] >= T - pd.Timedelta(days=180)) & (inv["date"] < T - pd.Timedelta(days=90))].groupby("CustomerID")
    f["spend_90d"] = r90["rev"].sum().reindex(f.index).fillna(0.0); f["spend_prev_90d"] = rp["rev"].sum().reindex(f.index).fillna(0.0)
    f["invoices_90d"] = r90.size().reindex(f.index).fillna(0).astype(float); f["spend_trend"] = (f.spend_90d - f.spend_prev_90d) / (f.spend_90d + f.spend_prev_90d + 1.0)
    canc = past[past["cancel"]].groupby("CustomerID")["InvoiceNo"].nunique().reindex(f.index).fillna(0); f["return_share"] = canc / (f.frequency + canc)
    f["uk"] = (sales.groupby("CustomerID")["Country"].agg(lambda s: s.iloc[-1]).reindex(f.index) == "United Kingdom").astype(int)
    # inputs for the classical BG/NBD + Gamma-Gamma CLV baseline
    rep = inv.merge(f[["first"]], left_on="CustomerID", right_index=True); rep = rep[rep["date"] > rep["first"]]
    f["bg_frequency"] = (f.frequency - 1).clip(lower=0); f["bg_recency"] = span; f["bg_T"] = f.tenure_days; f["bg_monetary"] = rep.groupby("CustomerID")["rev"].mean().reindex(f.index)
    fs = fut[fut["sale"]]; fr = fs.groupby("CustomerID")["rev"].sum().reindex(f.index).fillna(0.0)
    f["future_revenue"] = fr; f["churn"] = (fr <= 0).astype(int); f["snapshot"] = T; f["customer"] = f.index
    return f.drop(columns=["first", "last"]).reset_index(drop=True)


def build_panel(tx, cutoffs, horizon: int = 90) -> pd.DataFrame:
    return pd.concat([build_snapshot(tx, c, horizon) for c in cutoffs], ignore_index=True)


def usable_for_training(snapshot_dates, as_of, horizon: int = 90):
    """Snapshots whose label window has fully closed by ``as_of`` (no peeking at the future)."""
    return [d for d in snapshot_dates if pd.Timestamp(d) + pd.Timedelta(days=horizon) <= pd.Timestamp(as_of)]
