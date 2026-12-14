"""Automated nightly job.   python -m churn.scheduler --once   |   python -m churn.scheduler   (APScheduler cron, 02:00)"""
from __future__ import annotations
import argparse, json, logging, os
from pathlib import Path
import pandas as pd
from .data import RAW_DIR
from .service.alerts import send_alerts
from .service.core import nightly_cycle
from .service.storage import Store

log = logging.getLogger("churn.scheduler")


def load_input() -> pd.DataFrame:
    p = Path(os.getenv("CHURN_INPUT_CSV", Path(RAW_DIR).parent / "incoming" / "customers.csv"))
    if not p.exists(): p = RAW_DIR / "telco.csv"
    df = pd.read_csv(p)
    if "TotalCharges" in df.columns: df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def job():
    out = nightly_cycle(load_input(), Store(), send_alerts); log.info("run complete: %s", json.dumps(out, default=str)[:600]); return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(); ap.add_argument("--once", action="store_true"); ap.add_argument("--cron", default=os.getenv("CHURN_CRON", "0 2 * * *")); a = ap.parse_args()
    if a.once: print(json.dumps(job(), indent=2, default=str))
    else:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
        s = BlockingScheduler(); s.add_job(job, CronTrigger.from_crontab(a.cron)); log.info("scheduled '%s'", a.cron); s.start()
