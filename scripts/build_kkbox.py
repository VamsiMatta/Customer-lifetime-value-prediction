"""python scripts/build_kkbox.py --data-dir /path/to/kkbox-churn --cutoff 2017-01-31  ->  data/raw/kkbox_features.parquet"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.bigdata.kkbox import build_features
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--cutoff", required=True); ap.add_argument("--labels", default="train.csv")
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "raw" / "kkbox_features.parquet")); ap.add_argument("--memory-limit", default="3GB"); a = ap.parse_args()
print(build_features(a.data_dir, a.cutoff, a.out, a.labels, memory_limit=a.memory_limit))
