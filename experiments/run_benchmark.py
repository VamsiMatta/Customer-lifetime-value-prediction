"""Stage 1: train every model on every dataset with repeated stratified CV and store
validation + test predictions (so decision-strategy / sensitivity analyses need no re-training).

    python experiments/run_benchmark.py --datasets telco bank orange --repeats 2 --splits 5
    python experiments/run_benchmark.py --synthetic --datasets telco --repeats 1 --splits 3   # smoke test
"""
import argparse, sys, time
from pathlib import Path
import joblib, numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.calibration import Calibrator
from churn.data import list_available, load_dataset
from churn.models import MODEL_NAMES, make_pipeline

RESULTS = Path(__file__).resolve().parents[1] / "results"


def run_dataset(ds, models, repeats, splits, seed, tuned=None):
    X, y, clv = ds.X, ds.y, ds.clv
    cv = RepeatedStratifiedKFold(n_splits=splits, n_repeats=repeats, random_state=seed)
    records = []
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        fit, val = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed + fold)
        for m in models:
            t0 = time.time()
            pipe = make_pipeline(m, X.iloc[fit], seed + fold, (tuned or {}).get(m)).fit(X.iloc[fit], y[fit])
            p_val = pipe.predict_proba(X.iloc[val])[:, 1]
            p_te = pipe.predict_proba(X.iloc[te])[:, 1]
            cal = Calibrator().fit(p_val, y[val])
            rec = dict(dataset=ds.name, model=m, fold=fold, n_train=len(tr), n_test=len(te),
                       val=dict(y=y[val], p_raw=p_val, p_cal=cal.transform(p_val), clv=clv[val]),
                       test=dict(y=y[te], p_raw=p_te, p_cal=cal.transform(p_te), clv=clv[te]),
                       test_idx=te, calibrator=cal.method_)
            records.append(rec)
            print(f"[{ds.name}] fold {fold:02d} {m:5s} {time.time()-t0:5.1f}s", flush=True)
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-rows", type=int, default=None, help="stratified subsample for very large datasets (e.g. kkbox)")
    ap.add_argument("--tuned", action="store_true", help="use Optuna params from results/best_params_<dataset>.json for LGBM")
    ap.add_argument("--synthetic", action="store_true", help="schema-compatible fake data (smoke tests only)")
    a = ap.parse_args()
    names = a.datasets or list_available()
    if not names:
        sys.exit("No datasets found in data/raw. Run: python scripts/download_data.py")
    RESULTS.mkdir(exist_ok=True)
    for n in names:
        ds = load_dataset(n, synthetic=a.synthetic)
        if a.max_rows and len(ds.y) > a.max_rows:
            from sklearn.model_selection import train_test_split as _tts
            keep, _ = _tts(range(len(ds.y)), train_size=a.max_rows, stratify=ds.y, random_state=a.seed); keep = np.sort(np.array(keep))
            ds.X, ds.y, ds.clv, ds.sensitive = ds.X.iloc[keep].reset_index(drop=True), ds.y[keep], ds.clv[keep], ds.sensitive.iloc[keep].reset_index(drop=True); ds.meta['n'] = len(keep)
        print(f"== {n}: n={ds.meta['n']} churn_rate={ds.meta['churn_rate']:.3f} synthetic={a.synthetic}")
        import json; pf = RESULTS / f"best_params_{n}.json"; tuned = {"LGBM": json.loads(pf.read_text())} if a.tuned and pf.exists() else None
        if a.tuned: print("tuned params:", tuned)
        recs = run_dataset(ds, a.models, a.repeats, a.splits, a.seed, tuned)
        joblib.dump(dict(records=recs, synthetic=a.synthetic, meta=ds.meta, sensitive=ds.sensitive), RESULTS / f"preds_{n}.joblib")
