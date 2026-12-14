"""Business logic shared by the API and the scheduler."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from ..data import SPECS, clv_from_proxy, id_column, prepare_features
from ..drift import detect_drift
from ..explain import Explainer
from ..lifecycle import decide_targets, should_promote, train_bundle
from ..profit import CostParams, expected_value
from ..survival import clv_for
from . import registry


def cost_params_from_env() -> CostParams:
    return CostParams(float(os.getenv("GAMMA", 0.3)), float(os.getenv("OFFER_COST", 10)), float(os.getenv("CONTACT_COST", 1)))


def segment(target: bool, p_cal: float) -> str:
    return "LOW" if not target else ("HIGH" if p_cal >= 0.5 else "MEDIUM")


def score(bundle, raw_df: pd.DataFrame, explainer: Explainer | None = None, top_k: int = 3, survival: dict | None = None) -> list[dict]:
    ds = bundle.dataset; params = bundle.params
    X = prepare_features(raw_df, ds)[list(bundle.reference.columns)]
    clv, _ = clv_from_proxy(SPECS[ds]["proxy"](X), bundle.clv_scale); clv_proxy, method, months = clv.copy(), "proxy", None
    if survival is not None:                                  # model-based CLV in real $ (24-month, discounted, conditional on tenure)
        clv, S, _ = clv_for(survival, X); method = "survival"; months = S[:, 1:survival["horizon"] + 1].sum(axis=1)
        p_clf = p_cal_clf = None
    p_raw, p_cal, thr, tgt = decide_targets(bundle, X, clv, params)
    p_classifier = p_cal.copy()
    if survival is not None:       # decisions use P(leave within 12 months | still active today) from the survival model: it respects
        p_cal = 1 - S[:, min(12, survival["horizon"])]; tgt = p_cal > thr      # censoring, unlike a snapshot classifier on tenure (Telco artefact)
    p_cal = np.clip(p_cal, 0.01, 0.99)          # serving only: never display 0%/100% certainty (isotonic can hit the extremes)
    ev = expected_value(p_cal, clv, params)
    ids = raw_df[id_column(ds)].tolist() if id_column(ds) in raw_df.columns else list(range(len(raw_df)))
    reasons = {}                                   # SHAP only for customers we would act on
    if explainer is not None and tgt.any():
        idx = np.where(tgt)[0]; reasons = dict(zip(idx, explainer.reasons(X.iloc[idx], top_k)))
    return [dict(customer_id=ids[i], p_raw=float(p_raw[i]), p_cal=float(p_cal[i]), clv=float(clv[i]), clv_method=method, clv_proxy=float(clv_proxy[i]), p_classifier=float(p_classifier[i]), risk_horizon_months=12 if survival is not None else None,
                 expected_months=None if months is None else float(months[i]), threshold=float(thr[i]),
                 target=bool(tgt[i]), expected_value=float(ev[i]), segment=segment(bool(tgt[i]), float(p_cal[i])),
                 reasons=reasons.get(i, [])) for i in range(len(X))]


def nightly_cycle(df: pd.DataFrame, store, send_alerts_fn, alert_top_n: int = 10, psi_alert: float = 0.25) -> dict:
    """drift check -> (gated) retrain -> score everyone -> persist -> alert."""
    from .. import lifecycle  # noqa
    champ = registry.load_champion(); ds = champ.dataset; spec = SPECS[ds]; run: dict = {"dataset": ds}
    X_now = prepare_features(df, ds)[list(champ.reference.columns)]
    drift = detect_drift(champ.reference, X_now, psi_alert); run["drift"] = drift.summary()
    run["retrain"] = {"attempted": False}
    labelled = df[df[spec["target"]].notna()] if spec["target"] in df.columns else df.iloc[0:0]
    if drift.triggered and len(labelled) >= 500:
        run["retrain"]["attempted"] = True
        y_all = (labelled[spec["target"]] == spec["positive"]).astype(int).to_numpy(); X_all = prepare_features(labelled, ds)[list(champ.reference.columns)]
        clv_all, _ = clv_from_proxy(spec["proxy"](X_all), champ.clv_scale)
        cut = int(0.75 * len(X_all))             # time order = row order (or sort the CSV by date upstream)
        chall = train_bundle(X_all.iloc[:cut], y_all[:cut], champ.model_name, seed=1)
        ok, detail = should_promote(champ, chall, X_all.iloc[cut:], y_all[cut:], clv_all[cut:], champ.params)
        run["retrain"].update(promoted=bool(ok), detail=detail)
        if ok:
            new = train_bundle(X_all, y_all, champ.model_name, seed=2)
            for k in ("dataset", "clv_scale", "params"): setattr(new, k, getattr(champ, k))
            new.metrics = {**detail["challenger"], "gate": "champion/challenger"}; registry.save_bundle(new, promote=True); champ = new
    run["model_version"] = champ.version
    explainer = Explainer(champ, ds) if champ.model_name in ("XGB", "LGBM", "RF") else None
    recs = score(champ, df, explainer, survival=registry.load_survival(ds))
    run.update(n_scored=len(recs), n_targeted=int(sum(r["target"] for r in recs)), store=store.backend)
    run_id = store.save_run(run, recs); run["run_id"] = run_id
    top = sorted([r for r in recs if r["target"]], key=lambda r: -r["expected_value"])[:alert_top_n]
    run["alert"] = send_alerts_fn(top, run)
    return run
