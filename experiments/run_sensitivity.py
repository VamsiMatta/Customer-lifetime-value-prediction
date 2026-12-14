"""Robustness of the profit conclusions to the (assumed) economic parameters. Re-uses stored predictions."""
import itertools, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.evaluation import decide
from churn.profit import CostParams, oracle_profit, realized_profit

R = Path(__file__).resolve().parents[1] / "results"
GRID = dict(gamma=[0.1, 0.2, 0.3, 0.5], d=[5, 10, 20, 40], c=[0.5, 1, 2])
STRATS = ["S1_default_0.5", "S2_f1_threshold", "S3_profit_threshold", "S4_bayes_clv", "A1_bayes_uncal", "A2_bayes_mean_clv"]
rows = []
for f in sorted(R.glob("preds_*.joblib")):
    blob = joblib.load(f); name = f.stem.replace("preds_", "")
    for g, d, c in itertools.product(*GRID.values()):
        P = CostParams(g, d, c)
        for rec in blob["records"]:
            if rec["model"] not in ("XGB", "LR"): continue
            orc = oracle_profit(rec["test"]["y"], rec["test"]["clv"], P)
            for s in STRATS:
                tgt = decide(s, rec["val"], rec["test"], P)
                rows.append(dict(dataset=name, model=rec["model"], gamma=g, d=d, c=c, fold=rec["fold"], strategy=s, pct=100 * realized_profit(rec["test"]["y"], tgt, rec["test"]["clv"], P) / orc))
df = pd.DataFrame(rows); df.to_csv(R / "sensitivity_raw.csv", index=False)
m = df.groupby(["dataset", "model", "gamma", "d", "c", "strategy"]).pct.mean().unstack("strategy")
m["S4_minus_S3"] = m["S4_bayes_clv"] - m["S3_profit_threshold"]; m["S4_minus_S2"] = m["S4_bayes_clv"] - m["S2_f1_threshold"]
m.to_csv(R / "sensitivity_summary.csv")
print("S4 (proposed) vs S3 across", len(GRID["gamma"]) * len(GRID["d"]) * len(GRID["c"]), "cost settings:")
print(m.groupby(["dataset", "model"]).agg(win_rate_vs_S3=("S4_minus_S3", lambda x: (x > 0).mean()), mean_gain_vs_S3=("S4_minus_S3", "mean"), min_gain_vs_S3=("S4_minus_S3", "min"),
      win_rate_vs_S2=("S4_minus_S2", lambda x: (x > 0).mean()), mean_gain_vs_S2=("S4_minus_S2", "mean")).round(3).to_string())
for name, g in m.reset_index().groupby("dataset"):
    h = g[g.model == "XGB"].groupby(["gamma", "d"]).S4_minus_S3.mean().unstack()
    fig, ax = plt.subplots(figsize=(4.6, 3.6)); im = ax.imshow(h.values, cmap="RdYlGn", aspect="auto"); ax.set_xticks(range(len(h.columns))); ax.set_xticklabels(h.columns); ax.set_yticks(range(len(h.index))); ax.set_yticklabels(h.index)
    ax.set_xlabel("offer cost d"); ax.set_ylabel("acceptance rate gamma"); ax.set_title(f"{name}: S4 − S3 (pp of oracle profit)", fontsize=9); plt.colorbar(im); plt.tight_layout(); plt.savefig(R / f"fig_sensitivity_{name}.png", dpi=200); plt.close()
