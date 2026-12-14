"""Scale demo: synthesise KKBox-SCHEMA event files with DuckDB (millions of rows), run the out-of-core feature pipeline, then train LightGBM.
Data are synthetic (pipeline/engineering benchmark only; no scientific claim about churn).   python experiments/run_scale_demo.py --members 300000"""
import argparse, shutil, sys, time
from pathlib import Path
import duckdb, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.bigdata.kkbox import build_features
from churn.lifecycle import train_bundle, evaluate_bundle
from churn.data import build_dataset
R = Path(__file__).resolve().parents[1] / "results"

ap = argparse.ArgumentParser(); ap.add_argument("--members", type=int, default=300_000); ap.add_argument("--tx-per", type=int, default=6); ap.add_argument("--logs-per", type=int, default=50)
ap.add_argument("--workdir", default="/tmp/kk_scale"); a = ap.parse_args(); w = Path(a.workdir); shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True)
con = duckdb.connect(); con.execute("PRAGMA threads=4; SELECT setseed(0.42)"); N = a.members; T = N * a.tx_per; L = N * a.logs_per; t0 = time.time()
ymd = lambda e: f"CAST(strftime({e}, '%Y%m%d') AS INTEGER)"
con.execute(f"COPY (SELECT 'u'||i AS msno, CAST(random()<0.09 AS INTEGER) AS is_churn FROM range({N}) t(i)) TO '{w}/train.csv' (HEADER)")
con.execute(f"COPY (SELECT 'u'||i AS msno, CAST(1+random()*20 AS INT) AS city, CAST(CASE WHEN random()<.4 THEN 0 ELSE 15+random()*45 END AS INT) AS bd, CASE WHEN random()<.35 THEN NULL WHEN random()<.5 THEN 'male' ELSE 'female' END AS gender, CAST(3+random()*6 AS INT) AS registered_via, {ymd('DATE \'2012-01-01\' + CAST(random()*1800 AS INT)')} AS registration_init_time FROM range({N}) t(i)) TO '{w}/members.csv' (HEADER)")
con.execute(f"COPY (SELECT 'u'||CAST(random()*{N-1} AS BIGINT) AS msno, 30+CAST(random()*10 AS INT) AS payment_method_id, 30*(1+CAST(random()*2 AS INT)) AS payment_plan_days, 99+30*CAST(random()*3 AS INT) AS plan_list_price, 99+30*CAST(random()*3 AS INT)-20*CAST(random()<.2 AS INT) AS actual_amount_paid, CAST(random()<.7 AS INT) AS is_auto_renew, {ymd('DATE \'2016-01-01\' + CAST(random()*400 AS INT)')} AS transaction_date, {ymd('DATE \'2016-02-01\' + CAST(random()*400 AS INT)')} AS membership_expire_date, CAST(random()<.05 AS INT) AS is_cancel FROM range({T})) TO '{w}/transactions.csv' (HEADER)")
con.execute(f"COPY (SELECT 'u'||CAST(random()*{N-1} AS BIGINT) AS msno, {ymd('DATE \'2016-10-01\' + CAST(random()*180 AS INT)')} AS \"date\", CAST(random()*20 AS INT) AS num_25, CAST(random()*5 AS INT) AS num_50, CAST(random()*5 AS INT) AS num_75, CAST(random()*5 AS INT) AS num_985, CAST(random()*60 AS INT) AS num_100, 1+CAST(random()*80 AS INT) AS num_unq, random()*15000 AS total_secs FROM range({L})) TO '{w}/user_logs.csv' (HEADER)")
gen = time.time() - t0; size = sum(f.stat().st_size for f in w.glob("*.csv")) / 1e9; print(f"generated {N:,} members, {T:,} transactions, {L:,} log rows ({size:.2f} GB CSV) in {gen:.0f}s")
t0 = time.time(); info = build_features(w, "2016-12-31", w / "features.parquet", threads=4, memory_limit="2GB"); feat = time.time() - t0; print(f"DuckDB feature build (2GB memory cap): {feat:.0f}s -> {info}")
t0 = time.time(); df = pd.read_parquet(w / "features.parquet"); ds = build_dataset("kkbox", df); b = train_bundle(ds.X.iloc[: int(.8 * len(df))], ds.y[: int(.8 * len(df))], "LGBM", 0); fit = time.time() - t0
m = evaluate_bundle(b, ds.X.iloc[int(.8 * len(df)):], ds.y[int(.8 * len(df)):], ds.clv[int(.8 * len(df)):]); print(f"LightGBM train+calibrate on {int(.8*len(df)):,} rows: {fit:.0f}s | AUC {m['auc']:.3f} (synthetic labels are random -> ~0.5 expected)")
pd.DataFrame([dict(members=N, transactions=T, log_rows=L, csv_gb=round(size, 2), generate_s=round(gen), feature_build_s=round(feat), feature_rows_per_s=round((T + L) / feat), model_fit_s=round(fit), feature_table_rows=info["rows"])]).to_csv(R / "scale_demo.csv", index=False)
