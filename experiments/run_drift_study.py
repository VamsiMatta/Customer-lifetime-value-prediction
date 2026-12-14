"""Drift study: compare retraining policies under simulated covariate / concept drift.

Real churn datasets are not time-stamped, so drift is *simulated* (and must be reported as such):
  covariate : batch t is sampled with weights exp(alpha * t * z), z = standardised ``shift_col``
  concept   : in batch t, labels of rows with z>0 are flipped with prob min(q_max, rate * t)
Policies: static | scheduled | perf_trigger | psi_trigger | psi_gated | hybrid_gated (proposed: PSI OR perf-drop, gated) | always
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.data import list_available, load_dataset
from churn.drift import detect_drift
from churn.lifecycle import evaluate_bundle, should_promote, train_bundle
from churn.profit import CostParams

R = Path(__file__).resolve().parents[1] / "results"
SCENARIOS = {"none": dict(alpha=0, rate=0), "covariate": dict(alpha=0.12, rate=0),
             "concept": dict(alpha=0, rate=0.03), "both": dict(alpha=0.12, rate=0.03)}
POLICIES = ["static", "scheduled", "perf_trigger", "psi_trigger", "psi_gated", "hybrid_gated", "always"]
Q_MAX, WINDOW_PERIODS, SCHEDULE_EVERY, PSI_ALERT, AUC_DROP = 0.35, 4, 3, 0.25, 0.04


def make_stream(ds, T, scenario, seed):
    rng = np.random.default_rng(seed); cfg = SCENARIOS[scenario]
    n = len(ds.y); perm = rng.permutation(n); hist = perm[: int(0.3 * n)]; pool = perm[int(0.3 * n):]
    col = ds.X[ds.shift_col].astype(float); z_all = ((col - col.median()) / (col.std() + 1e-9)).to_numpy()
    B = int(0.5 * len(pool) / T); remaining = pool.copy(); periods = []
    for t in range(1, T + 1):
        w = np.exp(cfg["alpha"] * t * z_all[remaining]); w /= w.sum()
        pick = rng.choice(len(remaining), B, replace=False, p=w); batch = remaining[pick]; remaining = np.delete(remaining, pick)
        y = ds.y[batch].copy()
        q = min(Q_MAX, cfg["rate"] * t)
        flip = (z_all[batch] > 0) & (rng.random(B) < q); y[flip] = 1 - y[flip]
        periods.append((batch, y))
    return (hist, ds.y[hist]), periods, B


def run_policy(policy, ds, stream, B, params, seed):
    (h_idx, h_y), periods, _ = stream; X = ds.X
    def window(upto, model_rows):          # labelled data of periods[:upto] (+hist), most recent rows only
        idx = np.concatenate([h_idx] + [p[0] for p in periods[:upto]]); y = np.concatenate([h_y] + [p[1] for p in periods[:upto]])
        return idx[-model_rows:], y[-model_rows:]
    rows_w = WINDOW_PERIODS * B
    idx, y = window(0, rows_w); champ = train_bundle(X.iloc[idx], y, "XGB", seed); retrains = 0; out = []; last_auc = champ.val_auc
    for t in range(1, len(periods) + 1):
        b_idx, b_y = periods[t - 1]; Xt = X.iloc[b_idx]; retrain = False
        if policy == "scheduled": retrain = t > 1 and (t - 1) % SCHEDULE_EVERY == 0
        elif policy == "always": retrain = t > 1
        elif policy == "perf_trigger": retrain = t > 1 and last_auc < champ.val_auc - AUC_DROP
        elif policy in ("psi_trigger", "psi_gated"): retrain = t > 1 and detect_drift(champ.reference, Xt, PSI_ALERT).triggered
        elif policy == "hybrid_gated":
            retrain = t > 1 and (detect_drift(champ.reference, Xt, PSI_ALERT).triggered or last_auc < champ.val_auc - AUC_DROP)
        if retrain:
            if policy in ("psi_gated", "hybrid_gated"):
                i2, y2 = window(t - 2, rows_w); chall = train_bundle(X.iloc[i2], y2, "XGB", seed + t)     # trained WITHOUT period t-1
                pi, py = periods[t - 2]
                ok, _ = should_promote(champ, chall, X.iloc[pi], py, ds.clv[pi], params)               # judged on period t-1
                if ok:
                    i3, y3 = window(t - 1, rows_w); champ = train_bundle(X.iloc[i3], y3, "XGB", seed + t); retrains += 1
            else:
                i3, y3 = window(t - 1, rows_w); champ = train_bundle(X.iloc[i3], y3, "XGB", seed + t); retrains += 1
        m = evaluate_bundle(champ, Xt, b_y, ds.clv[b_idx], params); last_auc = m["auc"]
        out.append(dict(t=t, profit=m["profit"], auc=m["auc"], retrains=retrains))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", nargs="+", default=None); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--periods", type=int, default=10); ap.add_argument("--synthetic", action="store_true"); a = ap.parse_args()
    params = CostParams(); rows = []
    for name in a.datasets or list_available():
        ds = load_dataset(name, synthetic=a.synthetic)
        for sc in SCENARIOS:
            for seed in range(a.seeds):
                stream = make_stream(ds, a.periods, sc, seed)
                for pol in POLICIES:
                    for r in run_policy(pol, ds, stream, stream[2], params, seed): rows.append(dict(dataset=name, scenario=sc, seed=seed, policy=pol, **r))
                print(f"[{name}] {sc:9s} seed {seed} done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(R / "drift_periods.csv", index=False)
    summ = (df.groupby(["dataset", "scenario", "policy", "seed"]).agg(cum_profit=("profit", "sum"), mean_auc=("auc", "mean"), retrains=("retrains", "max"))
              .groupby(["dataset", "scenario", "policy"]).mean().round(3).reset_index())
    summ["policy"] = pd.Categorical(summ["policy"], POLICIES); summ = summ.sort_values(["dataset", "scenario", "policy"])
    summ.to_csv(R / "drift_summary.csv", index=False); print(summ.to_string(index=False))
    for name, g in df.groupby("dataset"):
        fig, axes = plt.subplots(1, 4, figsize=(18, 3.6), sharey=True)
        for ax, sc in zip(axes, SCENARIOS):
            for pol in POLICIES:
                s = g[(g.scenario == sc) & (g.policy == pol)].groupby("t").profit.mean().cumsum(); ax.plot(s.index, s.values, label=pol, lw=2.5 if pol == "hybrid_gated" else 1)
            ax.set_title(f"{name}: {sc}"); ax.set_xlabel("period")
        axes[0].set_ylabel("cumulative profit / customer"); axes[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(R / f"fig_drift_{name}.png", dpi=200); plt.close()
