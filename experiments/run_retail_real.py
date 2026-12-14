"""REAL time-stamped experiment on UCI Online Retail (monthly snapshots, 90-day horizon, forward-chaining).

 (1) churn models + calibrated profit decisions, stored as results/preds_retail.joblib so analyze.py treats it like any dataset
 (2) CLV: predicted vs the customers' ACTUAL next-90-day spend  (naive | BG/NBD+Gamma-Gamma | LightGBM Tweedie | churn x value hurdle)
 (3) REAL drift: PSI over months, and static vs retrained vs PSI-gated policies, using only labels that had closed by decision time
"""
import sys, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.calibration import Calibrator, expected_calibration_error
from churn.drift import feature_psi
from churn.evaluation import evaluate_fold
from churn.models import MODEL_NAMES, make_pipeline
from churn.profit import CostParams, bayes_threshold, oracle_profit, realized_profit
from churn.retail import FEATURES, build_panel, load_transactions, usable_for_training

R = Path(__file__).resolve().parents[1] / "results"; P = CostParams(); MARGIN, ANNUAL, H = 0.30, 4, 90
CUT = pd.date_range("2011-02-01", "2011-09-01", freq="MS"); TESTS = [pd.Timestamp(x) for x in ("2011-07-01", "2011-08-01", "2011-09-01")]


def split(df, seed):
    f, v = train_test_split(np.arange(len(df)), test_size=0.25, stratify=df.churn, random_state=seed); return df.iloc[f], df.iloc[v]


def value_model(fit):                      # E[spend in next 90d | customer is retained]  (trained on actives only)
    a = fit[fit.churn == 0]; return LGBMRegressor(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4, random_state=0).fit(a[FEATURES], np.log1p(a.future_revenue))


def clv_of(vm, X): return MARGIN * ANNUAL * np.expm1(vm.predict(X[FEATURES])).clip(min=0)


def fit_bundle(train, model="LGBM", seed=0):
    fit, val = split(train, seed); pipe = make_pipeline(model, fit[FEATURES], seed).fit(fit[FEATURES], fit.churn); pv = pipe.predict_proba(val[FEATURES])[:, 1]
    cal = Calibrator().fit(pv, val.churn.to_numpy()); vm = value_model(fit)
    return dict(pipe=pipe, cal=cal, vm=vm, ref=train[FEATURES].reset_index(drop=True), val=val, pv=pv, val_auc=roc_auc_score(val.churn, pv))


def predict(b, df): p = b["pipe"].predict_proba(df[FEATURES])[:, 1]; return p, b["cal"].transform(p), clv_of(b["vm"], df)


def profit_s4(b, df):
    p, pc, clv = predict(b, df); tgt = pc > bayes_threshold(clv, P); y = df.churn.to_numpy()
    return dict(auc=roc_auc_score(y, p), brier=brier_score_loss(y, pc), ece=expected_calibration_error(y, pc), profit=realized_profit(y, tgt, clv, P), oracle=oracle_profit(y, clv, P), targeted=float(tgt.mean()))


def capture(pred, actual, q=0.10):
    k = int(len(pred) * q); top = np.argsort(-pred)[:k]; return float(actual[top].sum() / max(actual.sum(), 1e-9))


if __name__ == "__main__":
    tx = load_transactions(); panel = build_panel(tx, CUT, H); snaps = list(panel.snapshot.unique()); records, clv_rows = [], []
    print(f"panel {panel.shape} | {len(tx):,} cleaned transaction lines | 90-day churn by snapshot:", panel.groupby("snapshot").churn.mean().round(3).tolist())
    for fold, s in enumerate(TESTS):
        tr = panel[panel.snapshot.isin(usable_for_training(snaps, s, H))]; te = panel[panel.snapshot == s].reset_index(drop=True); fit, val = split(tr, fold); vm = value_model(fit)
        val_clv, te_clv = clv_of(vm, val), clv_of(vm, te)
        for m in MODEL_NAMES:
            pipe = make_pipeline(m, fit[FEATURES], fold).fit(fit[FEATURES], fit.churn); pv, pt = pipe.predict_proba(val[FEATURES])[:, 1], pipe.predict_proba(te[FEATURES])[:, 1]; cal = Calibrator().fit(pv, val.churn.to_numpy())
            records.append(dict(dataset="retail", model=m, fold=fold, n_train=len(tr), n_test=len(te), val=dict(y=val.churn.to_numpy(), p_raw=pv, p_cal=cal.transform(pv), clv=val_clv),
                                test=dict(y=te.churn.to_numpy(), p_raw=pt, p_cal=cal.transform(pt), clv=te_clv), test_idx=np.arange(len(te)), calibrator=cal.method_))
        # ---- CLV vs ACTUAL future spend
        from lifetimes import BetaGeoFitter, GammaGammaFitter
        last = panel[panel.snapshot == max(usable_for_training(snaps, s, H))]; last = last[last.bg_T > 0]
        bgf = BetaGeoFitter(penalizer_coef=0.01).fit(last.bg_frequency, last.bg_recency, last.bg_T); rep = last[(last.bg_frequency > 0) & (last.bg_monetary > 0)]
        ggf = GammaGammaFitter(penalizer_coef=0.01).fit(rep.bg_frequency, rep.bg_monetary); t = te[te.bg_T > 0]
        n90 = bgf.conditional_expected_number_of_purchases_up_to_time(H, t.bg_frequency, t.bg_recency, t.bg_T)
        val_avg = np.where(t.bg_frequency > 0, ggf.conditional_expected_average_profit(t.bg_frequency, t.bg_monetary.fillna(rep.bg_monetary.mean())), rep.bg_monetary.mean())
        bgnbd = pd.Series(n90.to_numpy() * val_avg, index=t.index).reindex(te.index).fillna(0).to_numpy()
        tw = LGBMRegressor(objective="tweedie", tweedie_variance_power=1.3, n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=4, random_state=0).fit(fit[FEATURES], fit.future_revenue)
        clf = make_pipeline("LGBM", fit[FEATURES], 0).fit(fit[FEATURES], fit.churn); cal = Calibrator().fit(clf.predict_proba(val[FEATURES])[:, 1], val.churn.to_numpy())
        hurdle = (1 - cal.transform(clf.predict_proba(te[FEATURES])[:, 1])) * np.expm1(vm.predict(te[FEATURES])).clip(min=0)
        actual = te.future_revenue.to_numpy()
        for name, pred in {"naive: last-90d spend": te.spend_90d.to_numpy(), "BG/NBD + Gamma-Gamma": bgnbd, "LightGBM Tweedie (direct)": tw.predict(te[FEATURES]).clip(min=0), "LightGBM hurdle: P(active) x value": hurdle}.items():
            clv_rows.append(dict(test_snapshot=s.date(), method=name, spearman=spearmanr(pred, actual)[0], mae=float(np.abs(pred - actual).mean()), top10_revenue_capture=capture(pred, actual), mean_pred=float(pred.mean()), mean_actual=float(actual.mean())))
    joblib.dump(dict(records=records, synthetic=False, meta=dict(n=len(panel)), sensitive=pd.DataFrame()), R / "preds_retail.joblib")
    clv = pd.DataFrame(clv_rows); clv.to_csv(R / "retail_clv_eval.csv", index=False); print("\nCLV vs ACTUAL next-90-day spend (mean over 3 forward test months):"); print(clv.groupby("method")[["spearman", "mae", "top10_revenue_capture", "mean_pred", "mean_actual"]].mean().round(3).to_string())
    print("\nperfect-ranking ceiling for top-10% capture:", round(float(np.mean([capture(g.future_revenue.to_numpy(), g.future_revenue.to_numpy()) for _, g in panel[panel.snapshot.isin(TESTS)].groupby("snapshot")])), 3))
    # ---- REAL drift: PSI over months + retraining policies
    ref = panel[panel.snapshot == pd.Timestamp("2011-04-01")][FEATURES]; psi_rows = [dict(snapshot=s.date(), **{f: v for f, v in feature_psi(ref, panel[panel.snapshot == s][FEATURES]).items()}) for s in snaps]
    psi = pd.DataFrame(psi_rows).set_index("snapshot"); psi.to_csv(R / "retail_psi_by_month.csv"); print("\nmax PSI vs April by month:", psi.max(axis=1).round(3).to_dict(), "| top drifting feature in Sep:", psi.loc[snaps[-1].date()].idxmax(), round(psi.loc[snaps[-1].date()].max(), 3))
    out = []
    for pol in ["static", "always_retrain", "psi_gated_0.25", "psi_gated_0.10"]:
        champ = fit_bundle(panel[panel.snapshot.isin(usable_for_training(snaps, TESTS[0], H))]); retrains = 0
        for k, s in enumerate(TESTS):
            te = panel[panel.snapshot == s]; usable = usable_for_training(snaps, s, H); full = panel[panel.snapshot.isin(usable)]
            if k > 0 and pol != "static":
                trig = pol == "always_retrain" or feature_psi(champ["ref"], te[FEATURES]).max() >= float(pol.split("_")[-1])
                if trig and pol.startswith("psi"):                        # gate: challenger (without newest labelled snapshot) must beat champion ON that snapshot
                    newest = panel[panel.snapshot == max(usable)]; chall = fit_bundle(panel[panel.snapshot.isin(usable[:-1])], seed=k)
                    trig = profit_s4(chall, newest)["profit"] > profit_s4(champ, newest)["profit"]
                if trig: champ = fit_bundle(full, seed=k); retrains += 1
            m = profit_s4(champ, te); out.append(dict(policy=pol, test_snapshot=s.date(), retrains_so_far=retrains, pct_of_oracle=100 * m["profit"] / m["oracle"], **m))
    d = pd.DataFrame(out); d.to_csv(R / "retail_drift_policies.csv", index=False); print("\nREAL-drift policies (Jul, Aug, Sep 2011):"); print(d.round(3).to_string(index=False))
