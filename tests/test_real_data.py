import importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd, pytest
from churn.calibration import prior_shift
from churn.data import RAW_DIR, list_available, load_dataset

ROOT = Path(__file__).resolve().parents[1]


def test_prior_shift_recovers_base_rate_and_is_monotone():
    r = np.random.default_rng(0); x = r.normal(size=60000); y = (r.random(60000) < 1 / (1 + np.exp(-(x - 4)))).astype(int)    # rare outcome (~4%)
    bal = np.concatenate([np.where(y == 1)[0], np.where(y == 0)[0][: (y == 1).sum()]])                                       # 50/50 resample
    from sklearn.linear_model import LogisticRegression
    p_bal = LogisticRegression().fit(x[bal, None], y[bal]).predict_proba(x[:, None])[:, 1]
    p_nat = prior_shift(p_bal, 0.5, y.mean()); assert abs(p_nat.mean() - y.mean()) < 0.01 and p_bal.mean() > 0.3 and np.all(np.diff(p_nat[np.argsort(p_bal)]) >= -1e-12)


def test_downloader_spec_is_complete():
    spec = importlib.util.spec_from_file_location("dl", ROOT / "scripts" / "download_data.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert {"telco", "bank", "orange_train", "orange_test", "cell2cell", "retail"} <= set(m.FILES)
    assert all(v["urls"] and v["shape"] and v["provenance"] for v in m.FILES.values())


@pytest.mark.skipif(not (RAW_DIR / "cell2cell.csv").exists(), reason="real data not downloaded")
def test_cell2cell_protocol_and_samples_are_not_pooled():
    from churn.data import load_cell2cell_protocol
    tr, te, a, b = load_cell2cell_protocol(); assert len(tr.y) == 40000 and len(te.y) == 31047 and abs(a - 0.5) < 0.01 and abs(b - 0.0196) < 0.001
    assert load_dataset("cell2cell").meta["n"] == 31047                       # CV benchmark uses ONLY the natural-rate holdout


@pytest.mark.skipif(not list_available(), reason="real data not downloaded")
def test_real_datasets_match_manifest():
    man = json.loads((ROOT / "data" / "DATA_MANIFEST.json").read_text()); expect = {"telco": 7043, "bank": 10000, "orange": 3333, "cell2cell": 31047}
    for n in list_available():
        ds = load_dataset(n); assert ds.meta["n"] == expect[n] and set(np.unique(ds.y)) <= {0, 1} and ds.clv.min() >= 1 and not ds.X.isna().all().any()
    assert all(v["verified"] for v in man.values())
