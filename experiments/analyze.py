"""Stage 2: metrics, decision-strategy comparison, ablations, statistical tests, figures, LaTeX tables."""
import sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.evaluation import STRATEGIES, evaluate_fold
from churn.profit import CostParams
from churn.stats import friedman, holm, nadeau_bengio_t

R = Path(__file__).resolve().parents[1] / "results"
PARAMS = CostParams()
PROFIT_COLS = [f"profit__{s}" for s in STRATEGIES]


def load_all():
    rows, store = [], {}
    for f in sorted(R.glob("preds_*.joblib")):
        blob = joblib.load(f)
        for rec in blob["records"]:
            m = evaluate_fold(rec["val"], rec["test"], PARAMS)
            rows.append(dict(dataset=rec["dataset"], model=rec["model"], fold=rec["fold"],
                             n_train=rec["n_train"], n_test=rec["n_test"], **m))
        store[f.stem.replace("preds_", "")] = blob
    return pd.DataFrame(rows), store


def ms(s): return f"{s.mean():.3f} ± {s.std():.3f}"


def main():
    df, store = load_all()
    df.to_csv(R / "fold_metrics.csv", index=False)
    synthetic = any(b["synthetic"] for b in store.values())
    tag = "SYNTHETIC-SMOKE-TEST" if synthetic else "REAL"
    print(f"Loaded {len(df)} fold results ({tag})\n")

    # ---- Table 1: predictive performance of baselines
    t1 = df.groupby(["dataset", "model"]).agg(AUC=("auc", ms), PR_AUC=("pr_auc", ms), Lift10=("lift_top10", ms),
            Brier_raw=("brier_raw", ms), Brier_cal=("brier_cal", ms), ECE_raw=("ece_raw", ms), ECE_cal=("ece_cal", ms))
    t1.to_csv(R / "table1_model_performance.csv"); print("TABLE 1 – model performance\n", t1, "\n")

    # ---- Table 2: profit by decision strategy (% of oracle profit), per dataset x model
    for s in STRATEGIES:
        df[f"pct__{s}"] = 100 * df[f"profit__{s}"] / df["oracle_profit"]
    pct_cols = [f"pct__{s}" for s in STRATEGIES]
    t2 = df.groupby(["dataset", "model"])[pct_cols].mean().round(2)
    t2.columns = list(STRATEGIES); t2.to_csv(R / "table2_profit_pct_of_oracle.csv"); print("TABLE 2 – profit as % of perfect-classifier profit\n", t2, "\n")

    # ---- Table 3: paired tests, proposed S4 vs each alternative (Nadeau-Bengio, Holm-corrected within dataset)
    rows = []
    for (d, m), g in df.groupby(["dataset", "model"]):
        ref = g["profit__S4_bayes_clv"].to_numpy()
        for s in STRATEGIES:
            if s in ("S4_bayes_clv", "R_max_profit_rank"): continue
            diff = ref - g[f"profit__{s}"].to_numpy()
            t, p = nadeau_bengio_t(diff, int(g.n_train.iloc[0]), int(g.n_test.iloc[0]))
            rows.append(dict(dataset=d, model=m, vs=s, mean_gain_per_customer=diff.mean(), t=t, p=p))
    t3 = pd.DataFrame(rows)
    t3["p_holm"] = t3.groupby("dataset")["p"].transform(lambda x: holm(x.to_numpy()))
    t3.to_csv(R / "table3_significance_S4_vs_others.csv", index=False)
    print("TABLE 3 – S4 (proposed) vs alternatives (positive gain = S4 better)\n", t3.round(4).to_string(index=False), "\n")

    # ---- Friedman across (dataset, fold) blocks
    for name, col, items in [("models (AUC)", "auc", sorted(df.model.unique())), ("strategies (profit)", None, [s for s in STRATEGIES if s != "R_max_profit_rank"])]:
        if col:
            piv = df.pivot_table(index=["dataset", "fold"], columns="model", values=col)
        else:
            piv = df.groupby(["dataset", "fold"])[[f"profit__{s}" for s in items]].mean(); piv.columns = items
        st, p, ranks = friedman(piv.to_numpy())
        print(f"Friedman over {name}: chi2={st:.2f} p={p:.2e}; mean ranks:", dict(zip(piv.columns, np.round(ranks, 2))))

    # ---- Figures
    fig, axes = plt.subplots(1, df.dataset.nunique(), figsize=(5 * df.dataset.nunique(), 4), squeeze=False)
    for ax, (d, g) in zip(axes[0], df.groupby("dataset")):
        sub = g[g.model == "XGB"] if "XGB" in g.model.values else g
        v = sub[pct_cols].mean(); e = sub[pct_cols].std()
        ax.barh(range(len(v)), v.values, xerr=e.values, color=["#999"] * 3 + ["#1f77b4"] + ["#bbb"] * 2 + ["#ddd"])
        ax.set_yticks(range(len(v))); ax.set_yticklabels([s.split("_", 1)[0] + " " + s.split("_", 1)[1] for s in STRATEGIES], fontsize=7)
        ax.set_title(d); ax.set_xlabel("profit, % of perfect-classifier profit")
    plt.tight_layout(); plt.savefig(R / "fig_profit_strategies.png", dpi=200); plt.close()

    fig, axes = plt.subplots(1, len(store), figsize=(4.5 * len(store), 4), squeeze=False)
    for ax, (d, blob) in zip(axes[0], store.items()):
        recs = [r for r in blob["records"] if r["model"] == ("XGB" if any(r["model"] == "XGB" for r in blob["records"]) else blob["records"][0]["model"])]
        y = np.concatenate([r["test"]["y"] for r in recs])
        for key, lab in [("p_raw", "raw"), ("p_cal", "calibrated")]:
            p = np.concatenate([r["test"][key] for r in recs]); bins = np.quantile(p, np.linspace(0, 1, 11)); idx = np.clip(np.digitize(p, bins[1:-1]), 0, 9)
            ax.plot([p[idx == b].mean() for b in range(10)], [y[idx == b].mean() for b in range(10)], "o-", label=lab)
        ax.plot([0, 1], [0, 1], "k--", lw=.7); ax.set_title(d); ax.set_xlabel("predicted"); ax.set_ylabel("observed"); ax.legend()
    plt.tight_layout(); plt.savefig(R / "fig_reliability.png", dpi=200); plt.close()

    # ---- LaTeX for the paper
    (R / "table2_profit.tex").write_text(t2.to_latex(float_format="%.2f", caption="Profit (\\% of oracle) by decision strategy.", label="tab:profit"))
    (R / "RUN_TAG.txt").write_text(tag)
    print(f"\nSaved tables + figures to {R}  [{tag}]")


if __name__ == "__main__":
    main()
