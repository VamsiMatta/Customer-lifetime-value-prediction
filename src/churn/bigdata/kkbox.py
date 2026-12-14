"""Out-of-core feature engineering for the KKBox / WSDM-Cup-2018 churn data (Kaggle: kkbox-churn-prediction-challenge).

The raw files are large (transactions ~ tens of millions of rows, user_logs ~ hundreds of millions). DuckDB streams the CSVs
from disk with a memory cap, so a laptop can build the feature table; the output is a compact Parquet file (1 row / member).

Schema used (as published by the competition):
  train.csv         msno, is_churn
  transactions.csv  msno, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid, is_auto_renew,
                    transaction_date, membership_expire_date, is_cancel                (dates are ints YYYYMMDD)
  members.csv       msno, city, bd, gender, registered_via, registration_init_time
  user_logs.csv     msno, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs

LEAKAGE CONTROL: every event dated after ``cutoff`` is dropped. Choose a cutoff BEFORE the label window of the train file you
use (check the competition's churn definition for your label version). NOTE: written from the published schema and unit-tested
on a schema-compatible mini sample; it has not been run on the full Kaggle download in the authoring environment.
"""
from __future__ import annotations
from pathlib import Path
import duckdb


def _d(col): return f"strptime(CAST({col} AS VARCHAR), '%Y%m%d')::DATE"


def build_features(data_dir: str | Path, cutoff: str, out_path: str | Path, labels: str = "train.csv",
                   threads: int = 4, memory_limit: str = "3GB") -> dict:
    d = Path(data_dir); out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(); con.execute(f"PRAGMA threads={threads}; PRAGMA memory_limit='{memory_limit}'")
    q = f"""
    COPY (
      WITH lab AS (SELECT msno, CAST(is_churn AS INTEGER) AS is_churn FROM read_csv('{d/labels}', header=true)),
      tx AS (SELECT msno, payment_plan_days, plan_list_price, actual_amount_paid, is_auto_renew, is_cancel,
                    {_d('transaction_date')} AS tdate, {_d('membership_expire_date')} AS edate
             FROM read_csv('{d/'transactions.csv'}', header=true) WHERE {_d('transaction_date')} <= DATE '{cutoff}'),
      txa AS (SELECT msno, count(*) AS n_trans, sum(actual_amount_paid) AS total_paid, avg(actual_amount_paid) AS avg_paid,
                    avg(plan_list_price) AS avg_list_price, avg(payment_plan_days) AS avg_plan_days, avg(is_auto_renew) AS auto_renew_share,
                    sum(is_cancel) AS n_cancel, max(tdate) AS last_tdate, arg_max(is_auto_renew, tdate) AS last_auto_renew,
                    arg_max(is_cancel, tdate) AS last_is_cancel, arg_max(edate, tdate) AS last_expire,
                    sum(CASE WHEN plan_list_price > actual_amount_paid THEN 1 ELSE 0 END) AS n_discounted
              FROM tx GROUP BY msno),
      mem AS (SELECT msno, city, CASE WHEN bd BETWEEN 10 AND 90 THEN bd END AS age, gender, registered_via,
                    {_d('registration_init_time')} AS reg FROM read_csv('{d/'members.csv'}', header=true)
              WHERE {_d('registration_init_time')} IS NULL OR {_d('registration_init_time')} <= DATE '{cutoff}'),
      lg AS (SELECT msno, {_d('"date"')} AS ldate, num_25, num_100, num_unq, total_secs
             FROM read_csv('{d/'user_logs.csv'}', header=true) WHERE {_d('"date"')} <= DATE '{cutoff}'),
      lga AS (SELECT msno,
                    sum(CASE WHEN ldate > DATE '{cutoff}' - 7  THEN total_secs END) AS secs_7d,
                    sum(CASE WHEN ldate > DATE '{cutoff}' - 30 THEN total_secs END) AS secs_30d,
                    sum(CASE WHEN ldate > DATE '{cutoff}' - 30 THEN num_unq END)    AS uniq_songs_30d,
                    sum(CASE WHEN ldate > DATE '{cutoff}' - 30 THEN num_25 END) * 1.0 /
                        NULLIF(sum(CASE WHEN ldate > DATE '{cutoff}' - 30 THEN num_25 + num_100 END), 0) AS skip_share_30d,
                    count(DISTINCT CASE WHEN ldate > DATE '{cutoff}' - 30 THEN ldate END) AS active_days_30d,
                    sum(CASE WHEN ldate > DATE '{cutoff}' - 60 AND ldate <= DATE '{cutoff}' - 30 THEN total_secs END) AS secs_prev_30d
              FROM lg GROUP BY msno)
      SELECT lab.msno, lab.is_churn, mem.city, mem.age, mem.gender, mem.registered_via,
             date_diff('day', mem.reg, DATE '{cutoff}') AS tenure_days,
             txa.n_trans, txa.total_paid, txa.avg_paid, txa.avg_list_price, txa.avg_plan_days, txa.auto_renew_share, txa.n_cancel,
             txa.last_auto_renew, txa.last_is_cancel, txa.n_discounted,
             date_diff('day', txa.last_tdate, DATE '{cutoff}') AS days_since_last_tx,
             date_diff('day', DATE '{cutoff}', txa.last_expire) AS days_to_expire,
             lga.secs_7d, lga.secs_30d, lga.uniq_songs_30d, lga.skip_share_30d, lga.active_days_30d,
             lga.secs_30d / NULLIF(lga.secs_prev_30d, 0) AS usage_ratio_30d_vs_prev
      FROM lab LEFT JOIN mem USING (msno) LEFT JOIN txa USING (msno) LEFT JOIN lga USING (msno)
    ) TO '{out_path}' (FORMAT parquet, COMPRESSION zstd)"""
    con.execute(q)
    n, churn = con.execute(f"SELECT count(*), avg(is_churn) FROM read_parquet('{out_path}')").fetchone()
    return dict(rows=int(n), churn_rate=float(churn), out=str(out_path), cutoff=cutoff)
