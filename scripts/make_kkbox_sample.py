"""Create a tiny KKBox-SCHEMA-compatible sample (fake data) to test the DuckDB pipeline. Includes events AFTER the cutoff on purpose."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/kkbox_sample"); out.mkdir(parents=True, exist_ok=True); r = np.random.default_rng(0); n = 800
ids = [f"u{i}" for i in range(n)]; fmt = lambda s: s.dt.strftime("%Y%m%d").astype(int)
pd.DataFrame(dict(msno=ids, is_churn=(r.random(n) < .1).astype(int))).to_csv(out / "train.csv", index=False)
pd.DataFrame(dict(msno=ids, city=r.integers(1, 20, n), bd=np.where(r.random(n) < .4, 0, r.integers(15, 60, n)), gender=r.choice(["male", "female", None], n),
                  registered_via=r.choice([3, 4, 7, 9], n), registration_init_time=fmt(pd.Series(pd.to_datetime("2013-01-01") + pd.to_timedelta(r.integers(0, 1500, n), "D"))))).to_csv(out / "members.csv", index=False)
m = n * 6; u = r.choice(ids, m); td = pd.Series(pd.to_datetime("2016-06-01") + pd.to_timedelta(r.integers(0, 330, m), "D")); price = r.choice([99, 129, 149, 180], m)
pd.DataFrame(dict(msno=u, payment_method_id=r.integers(30, 41, m), payment_plan_days=r.choice([30, 90, 410], m), plan_list_price=price, actual_amount_paid=price - r.choice([0, 0, 20], m),
                  is_auto_renew=r.integers(0, 2, m), transaction_date=fmt(td), membership_expire_date=fmt(td + pd.Timedelta(days=30)), is_cancel=(r.random(m) < .05).astype(int))).to_csv(out / "transactions.csv", index=False)
k = n * 40; ld = pd.Series(pd.to_datetime("2016-12-01") + pd.to_timedelta(r.integers(0, 120, k), "D"))
pd.DataFrame(dict(msno=r.choice(ids, k), date=fmt(ld), num_25=r.integers(0, 20, k), num_50=r.integers(0, 5, k), num_75=r.integers(0, 5, k), num_985=r.integers(0, 5, k), num_100=r.integers(0, 60, k),
                  num_unq=r.integers(1, 80, k), total_secs=r.random(k) * 15000)).to_csv(out / "user_logs.csv", index=False)
print("sample written to", out)
