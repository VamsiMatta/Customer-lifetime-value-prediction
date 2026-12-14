import subprocess, sys
from pathlib import Path
import pandas as pd
from churn.bigdata.kkbox import build_features
from churn.data import build_dataset, SPECS

ROOT = Path(__file__).resolve().parents[1]


def test_kkbox_pipeline_no_leakage(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_kkbox_sample.py"), str(tmp_path / "raw")], check=True, capture_output=True)
    cutoff = "2016-12-31"
    info = build_features(tmp_path / "raw", cutoff, tmp_path / "f.parquet", threads=1)
    df = pd.read_parquet(tmp_path / "f.parquet")
    assert info["rows"] == len(df) == 800                      # one row per labelled member, joins did not duplicate
    assert (df.days_since_last_tx.dropna() >= 0).all()          # last transaction is on/before the cutoff -> nothing from the future
    assert df.active_days_30d.max() <= 30 and df.secs_30d.dropna().ge(0).all()
    ds = build_dataset("kkbox", df)                             # plugs into the existing benchmark machinery
    assert ds.X.shape[0] == 800 and "msno" not in ds.X.columns and ds.clv.min() >= 1
