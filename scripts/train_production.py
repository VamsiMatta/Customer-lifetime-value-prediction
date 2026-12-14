"""Train + register the production champion.  python scripts/train_production.py --dataset telco --model XGB"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sklearn.model_selection import train_test_split
from churn.data import load_dataset
from churn.lifecycle import evaluate_bundle, train_bundle
from churn.profit import CostParams
from churn.service import registry

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="telco"); ap.add_argument("--model", default="XGB"); ap.add_argument("--synthetic", action="store_true"); a = ap.parse_args()
ds = load_dataset(a.dataset, synthetic=a.synthetic); params = CostParams()
tr, te = train_test_split(range(len(ds.y)), test_size=0.2, stratify=ds.y, random_state=0); tr, te = list(tr), list(te)
b = train_bundle(ds.X.iloc[tr], ds.y[tr], a.model, seed=0)
b.metrics = evaluate_bundle(b, ds.X.iloc[te], ds.y[te], ds.clv[te], params)
b.dataset, b.clv_scale, b.params = a.dataset, ds.meta["clv_scale"], params
v = registry.save_bundle(b); print("registered", v, b.metrics)
from churn.survival import SURVIVAL_SPECS, concordance, train_production_survival
if a.dataset in SURVIVAL_SPECS:
    sv = train_production_survival(ds, a.dataset); print("survival model saved:", registry.save_survival(sv), f"({sv['n_rows']:,} person-month rows)")
