"""Large-scale simulation study: survival CLV + uplift targeting vs the earlier risk/profit rules, with timing.

    python experiments/run_large_scale.py --n 150000 --train-customers 50000
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.lifecycle import train_bundle
from churn.profit import CostParams, bayes_threshold
from churn.simulate import SimConfig, simulate
from churn.survival import HazardModel
from churn.uplift import SurvivalUplift, SurvivalUpliftS, auuc, cumulative_gain_curve, cutoff_from_gain, dr_gain_hat

R = Path(__file__).resolve().parents[1] / "results"


def evaluate(name, X, D, cfg, models, idx, label, cuts=None):
    """Profit of every targeting policy on test customers `idx`, scored with TRUE potential outcomes."""
    te = X.iloc[idx]; net = D.true_gain[idx] - cfg.offer_cost - cfg.contact_cost       # realised net gain if this customer is targeted
    p_cal = models["clf"].predict(te)[1]; proxy = te["monthly_revenue"].to_numpy() * cfg.margin_rate * 12
    gam = CostParams(gamma=0.3, d=cfg.offer_cost, c=cfg.contact_cost)
    clv_s = models["haz"].clv(te, D.margin[idx], 0, cfg.horizon, cfg.monthly_discount)
    dclv, _, _ = models["upl"].delta_clv(te, D.margin[idx], cfg.horizon, cfg.monthly_discount)
    dclv_s, _, _ = models["upl_s"].delta_clv(te, D.margin[idx], cfg.horizon, cfg.monthly_discount)
    pol = {"P0_target_nobody": np.zeros(len(idx), bool),
           "P1_risk>=0.5 (classic)": p_cal >= 0.5,
           "P2_Bayes+proxy CLV (v1)": p_cal > bayes_threshold(proxy, gam),
           "P3_Bayes+survival CLV": p_cal > bayes_threshold(clv_s, gam),
           "P4a_UPLIFT T-learner dCLV": (dclv - cfg.offer_cost - cfg.contact_cost) > 0,
           "P4b_UPLIFT S-learner dCLV": (dclv_s - cfg.offer_cost - cfg.contact_cost) > 0,
           **({"R1_risk rank + DR cutoff": p_cal >= cuts["risk"], "P4c_UPLIFT S-learner rank + DR cutoff (proposed)": dclv_s >= cuts["uplift_s"]} if cuts else {}),
           "P5_oracle (clairvoyant)": net > 0}
    rows = [dict(setting=label, policy=k, profit_per_customer=float(net[m].sum() / len(idx)), targeted_pct=float(100 * m.mean())) for k, m in pol.items()]
    ranks = {"risk p": p_cal, "survival-CLV x risk": p_cal * clv_s, "dCLV T-learner": dclv, "dCLV S-learner": dclv_s, "oracle": net}
    return rows, ranks, dict(clv_s=clv_s, proxy=proxy, dclv=dclv, dclv_s=dclv_s, p_cal=p_cal)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=150_000); ap.add_argument("--train-customers", type=int, default=50_000); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    cfg = SimConfig(); t0 = time.time(); D = simulate(a.n, a.seed, cfg); gen_s = time.time() - t0
    n = a.n; rng = np.random.default_rng(a.seed); perm = rng.permutation(n); tr, te = perm[: int(0.6 * n)], perm[int(0.6 * n):]
    print(f"simulated {n:,} customers in {gen_s:.1f}s | churn<=24m {D.event.mean():.2%} | mean true uplift ${D.true_gain.mean():.2f}")
    va_n = int(0.2 * len(tr)); va, tr = tr[:va_n], tr[va_n:]            # va: randomised hold-out used ONLY to pick the cut-off
    X, ctrl = D.X, ~D.treat; trc = tr[ctrl[tr]]; hk = dict(max_train_customers=a.train_customers, n_jobs=4)
    timing = {}
    t = time.time(); y12 = ((D.event == 1) & (D.duration <= 12)).astype(int)
    clf = train_bundle(X.iloc[trc], y12[trc], "LGBM", 0); timing["classifier_fit_s"] = time.time() - t
    t = time.time(); haz = HazardModel(**hk).fit(X.iloc[trc], D.duration[trc], D.event[trc]); timing["hazard_fit_s"] = time.time() - t
    t = time.time(); upl = SurvivalUplift(**hk).fit(X.iloc[tr], D.duration[tr], D.event[tr], D.treat[tr]); timing["uplift_fit_s"] = time.time() - t
    t = time.time(); upl_s = SurvivalUpliftS(**hk).fit(X.iloc[tr], D.duration[tr], D.event[tr], D.treat[tr]); timing["uplift_S_fit_s"] = time.time() - t
    models = dict(clf=clf, haz=haz, upl=upl, upl_s=upl_s); print({k: round(v, 1) for k, v in timing.items()}, "| hazard rows", f"{haz.n_rows_:,}")
    cost = cfg.offer_cost + cfg.contact_cost; V_obs = np.where(D.treat, D.V1, D.V0); Xv = X.iloc[va]
    d_v, c0_v, c1_v = upl_s.delta_clv(Xv, D.margin[va], cfg.horizon, cfg.monthly_discount)
    g_hat = dr_gain_hat(d_v, c0_v, c1_v, V_obs[va], D.treat[va], cfg.treat_frac)               # same unbiased gain estimate for every ranking
    cuts = dict(risk=cutoff_from_gain(models["clf"].predict(Xv)[1], g_hat, cost)[0], uplift_s=cutoff_from_gain(d_v, g_hat, cost)[0])
    print("DR cut-offs", cuts, "| est. avg effect on hold-out $%.2f vs true $%.2f" % (g_hat.mean(), (D.V1 - D.V0)[va].mean()))
    t = time.time(); rows, ranks, aux = evaluate("in-distribution", X, D, cfg, models, te, "in-distribution", cuts); timing["score_all_policies_s"] = time.time() - t
    timing["score_customers_per_s"] = len(te) / timing["score_all_policies_s"]
    # drifted population (later cohort): same models, shifted customers
    Ds = simulate(max(a.n // 3, 20000), a.seed + 7, cfg, shift=0.8); rows_s, ranks_s, _ = evaluate("drifted cohort", Ds.X, Ds, cfg, models, np.arange(len(Ds.X)), "drifted cohort", cuts)
    res = pd.DataFrame(rows + rows_s); res["pct_of_oracle"] = res.groupby("setting").profit_per_customer.transform(lambda s: 100 * s / s.max()); res.to_csv(R / "large_scale_policies.csv", index=False)
    print(res.round(3).to_string(index=False))
    # --- CLV accuracy vs ground truth (control customers in test)
    c = ctrl[te]; V0 = D.V0[te][c]; cs, px = aux["clv_s"][c], aux["proxy"][c]
    dec = pd.qcut(cs, 10, labels=False, duplicates="drop"); cal = pd.DataFrame(dict(decile=dec, predicted=cs, realised=V0)).groupby("decile").mean().round(2)
    clv_acc = dict(spearman_survival=float(spearmanr(cs, V0)[0]), spearman_proxy=float(spearmanr(px, V0)[0]), mae_survival=float(np.abs(cs - V0).mean()),
                   mean_pred_survival=float(cs.mean()), mean_true=float(V0.mean()), r2_proxy_linear=float(np.corrcoef(px, V0)[0, 1] ** 2), r2_survival_linear=float(np.corrcoef(cs, V0)[0, 1] ** 2))
    cal.to_csv(R / "large_scale_clv_calibration.csv"); print("\nCLV accuracy vs ground truth:", {k: round(v, 3) for k, v in clv_acc.items()}); print(cal.T.to_string())
    ups = dict(auuc={k: auuc(v, D.true_gain[te] - cfg.offer_cost - cfg.contact_cost) for k, v in ranks.items()},
               spearman_T=float(spearmanr(aux["dclv"], (D.V1 - D.V0)[te])[0]), spearman_S=float(spearmanr(aux["dclv_s"], (D.V1 - D.V0)[te])[0]))
    print("\nranking quality (AUUC, higher better):", {k: round(v, 3) for k, v in ups["auuc"].items()}, "| rank corr w/ true uplift  T:", round(ups["spearman_T"], 3), " S:", round(ups["spearman_S"], 3))
    json.dump(dict(n=n, timing=timing, clv_accuracy=clv_acc, uplift=ups, hazard_rows=haz.n_rows_), open(R / "large_scale_summary.json", "w"), indent=2)
    # --- figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for k, v in ranks.items(): ax[0].plot(np.linspace(0, 100, len(v) + 1), cumulative_gain_curve(v, D.true_gain[te] - cfg.offer_cost - cfg.contact_cost), label=k)
    ax[0].set_xlabel("% of customers targeted (ranked)"); ax[0].set_ylabel("cumulative realised profit / customer"); ax[0].legend(fontsize=7); ax[0].set_title("Who to target? profit curves")
    base = res[res.setting == "in-distribution"]; ax[1].barh(base.policy, base.profit_per_customer, color=["#bbb", "#999", "#7aa", "#4a9", "#9b7bff", "#b9a8ff", "#8a8", "#6c3ff5", "#ddd"]); ax[1].set_title("Profit per customer by policy"); ax[1].tick_params(labelsize=7)
    ax[2].plot(cal.predicted, cal.realised, "o-"); lim = [0, max(cal.predicted.max(), cal.realised.max()) * 1.05]; ax[2].plot(lim, lim, "k--", lw=.7); ax[2].set_xlabel("predicted 24-month CLV ($)"); ax[2].set_ylabel("realised"); ax[2].set_title("Survival CLV calibration (deciles)")
    plt.tight_layout(); plt.savefig(R / "fig_large_scale.png", dpi=200)
