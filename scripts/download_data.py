"""Download + VERIFY the real public datasets used in the paper. Writes data/raw/* and data/DATA_MANIFEST.json.
Every file is checked against its known shape and churn rate (and pinned MD5 where we verified two independent mirrors).
    python scripts/download_data.py            # all datasets
    python scripts/download_data.py --only telco bank
"""
import argparse, hashlib, json, sys, urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "data" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
GH = "https://raw.githubusercontent.com/"
FILES = {
    "telco": dict(out="telco.csv", urls=[GH + "IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"], shape=(7043, 21), target=("Churn", "Yes"), rate=0.2654,
                  provenance="IBM Cognos sample data set (published by IBM for demos; IBM labels it sample data). Treat as a public benchmark."),
    "bank": dict(out="bank.csv", urls=[GH + "MinhTuanDev25/MLOps/main/Churn_Modelling.csv", GH + "aryan-Patel-web/Customer-Churn-ANN-Classification-DeepLearning/main/Churn_Modelling.csv"],
                 shape=(10000, 14), target=("Exited", 1), rate=0.2037, md5="7321aa9a1e",
                 provenance="Public 'Churn Modelling' file (Kaggle). Origin undocumented - treat as a public benchmark, not documented operational data."),
    "orange_train": dict(out="orange_train.csv", urls=[GH + "Mohamedalmasr/Logistic_Regressionfor_Model_churn-bigml-80/main/churn-bigml-80.csv"], shape=(2666, 20), target=("Churn", True), rate=0.1455,
                         provenance="BigML/Orange telecom churn, 80% split (3,333 accounts in total). Origin undocumented."),
    "orange_test": dict(out="orange_test.csv", urls=[GH + "leobasaeff-netizen/churn-bigml-20/main/churn-bigml-20.csv", GH + "Mohamedalmasr/SVM_Classifier_Model_churn-bigml-20/main/churn-bigml-20.csv"],
                        shape=(667, 20), target=("Churn", True), rate=0.1424, provenance="BigML/Orange telecom churn, 20% split."),
    "cell2cell": dict(out="cell2cell.csv", urls=[GH + "dakshtamehta/Cell2Cell/main/cell2cell_full.csv"], shape=(71047, 77), target=("Churn", 1), rate=0.2899, md5="2ed29483f3",
                      provenance="Duke University / Teradata Center for CRM Cell2Cell: anonymised records of a US wireless carrier. 40,000 OVERSAMPLED rows (50% churn) + 31,047 natural holdout rows (1.96% churn). Second mirror (jmoy409/The_Churn_Game) agrees on every customer and label."),
    "retail": dict(out="online_retail.csv", urls=[GH + "joshkong91/CLV-Customer-Lifetime-Value-Modeling/main/retails_online.csv"], shape=(541909, 8), md5="5d295417e5",
                   provenance="UCI Online Retail: real transactions of a UK online gift retailer, 2010-12-01..2011-12-09 (541,909 rows, 4,372 identified customers). No churn label - derived from purchase behaviour."),
}


def md5(p): return hashlib.md5(Path(p).read_bytes()).hexdigest()[:10]


def fetch(name, spec):
    dst = RAW / spec["out"]
    if not dst.exists():
        for u in spec["urls"]:
            try:
                print(f"  downloading {u}"); urllib.request.urlretrieve(u, dst); break
            except Exception as e: print("   failed:", e)
        else: raise SystemExit(f"could not download {name}")
    df = pd.read_csv(dst, low_memory=False, encoding="latin1" if name == "retail" else None)
    ok = df.shape == spec["shape"]; info = dict(file=spec["out"], rows=len(df), cols=df.shape[1], md5=md5(dst), shape_ok=ok, provenance=spec["provenance"])
    if "target" in spec:
        col, pos = spec["target"]; rate = float((df[col] == pos).mean()); info.update(churn_rate=round(rate, 4), rate_ok=abs(rate - spec["rate"]) < 0.002)
    if "md5" in spec: info["md5_ok"] = info["md5"] == spec["md5"]
    bad = [k for k in ("shape_ok", "rate_ok", "md5_ok") if k in info and not info[k]]
    print(f"  {name:12s} {df.shape}  {'VERIFIED' if not bad else 'MISMATCH: ' + ','.join(bad)}"); info["verified"] = not bad; return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); a = ap.parse_args(); man = {}
    for n, s in FILES.items():
        if a.only and n not in a.only: continue
        man[n] = fetch(n, s)
    (ROOT / "data" / "DATA_MANIFEST.json").write_text(json.dumps(man, indent=2)); print("manifest ->", ROOT / "data" / "DATA_MANIFEST.json")
    if not all(v["verified"] for v in man.values()): sys.exit("Some files failed verification - do NOT use them for reported results.")
