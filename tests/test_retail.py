import pandas as pd, numpy as np
from churn.retail import build_snapshot, usable_for_training


def _tx():
    rows = [  # customer, invoice, date, qty, price
        (1, "A1", "2011-01-05", 2, 10.0), (1, "A2", "2011-02-10", 1, 30.0), (1, "A3", "2011-03-20", 4, 5.0),   # A3 is AFTER the 2011-03-01 cutoff
        (2, "B1", "2011-01-15", 1, 50.0),                                                                       # never returns -> churn
        (3, "C1", "2011-04-01", 1, 99.0)]                                                                       # first purchase after cutoff -> not in snapshot
    d = pd.DataFrame(rows, columns=["CustomerID", "InvoiceNo", "d", "Quantity", "UnitPrice"]); d["date"] = pd.to_datetime(d.d); d["StockCode"] = "S"; d["Country"] = "United Kingdom"
    d["cancel"] = False; d["sale"] = True; d["rev"] = d.Quantity * d.UnitPrice; return d


def test_snapshot_has_no_future_information():
    s = build_snapshot(_tx(), "2011-03-01", 90).set_index("customer")
    assert set(s.index) == {1, 2}                                   # customer 3 had not bought yet
    assert s.loc[1, "frequency"] == 2 and s.loc[1, "monetary_total"] == 50.0   # A3 (post-cutoff) excluded from features
    assert s.loc[1, "future_revenue"] == 20.0 and s.loc[1, "churn"] == 0      # ... but it IS the label
    assert s.loc[2, "churn"] == 1 and s.loc[2, "future_revenue"] == 0.0
    assert s.loc[1, "recency_days"] == (pd.Timestamp("2011-03-01") - pd.Timestamp("2011-02-10")).days


def test_label_availability_rule():
    ok = usable_for_training(["2011-02-01", "2011-04-01", "2011-06-01"], "2011-07-01", 90)
    assert [str(pd.Timestamp(x).date()) for x in ok] == ["2011-02-01", "2011-04-01"]     # June snapshot's labels close 2011-08-30
