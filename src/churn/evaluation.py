"""Decision strategies + metrics computed from stored (validation, test) predictions.
Keeping predictions on disk lets sensitivity analysis re-run without re-training."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from .calibration import expected_calibration_error
from .profit import (CostParams, bayes_threshold, best_global_threshold, max_profit_ranking,
                     oracle_profit, realized_profit)

STRATEGIES = {
    "S1_default_0.5":      "Flag if p_raw >= 0.5 (common practice)",
    "S2_f1_threshold":     "Global threshold tuned for F1 on validation",
    "S3_profit_threshold": "Global threshold tuned for profit on validation",
    "S4_bayes_clv":        "PROPOSED: calibrated p > customer-specific Bayes threshold",
    "A1_bayes_uncal":      "Ablation: Bayes threshold WITHOUT calibration",
    "A2_bayes_mean_clv":   "Ablation: calibrated, but one threshold from mean CLV (no CLV-awareness)",
    "R_max_profit_rank":   "Reference: best top-k cut-off chosen with test labels (oracle cut-off)",
}


def decide(strategy: str, val: dict, test: dict, params: CostParams):
    """val/test: dict(y, p_raw, p_cal, clv). Returns boolean target mask on test."""
    if strategy == "S1_default_0.5":
        return test["p_raw"] >= 0.5
    if strategy == "S2_f1_threshold":
        return test["p_raw"] >= best_global_threshold(val["y"], val["p_raw"], val["clv"], params, "f1")
    if strategy == "S3_profit_threshold":
        return test["p_raw"] >= best_global_threshold(val["y"], val["p_raw"], val["clv"], params, "profit")
    if strategy == "S4_bayes_clv":
        return test["p_cal"] > bayes_threshold(test["clv"], params)
    if strategy == "A1_bayes_uncal":
        return test["p_raw"] > bayes_threshold(test["clv"], params)
    if strategy == "A2_bayes_mean_clv":
        return test["p_cal"] > bayes_threshold(np.full_like(test["clv"], val["clv"].mean()), params)
    raise KeyError(strategy)


def evaluate_fold(val: dict, test: dict, params: CostParams) -> dict:
    y = test["y"]
    out = {
        "auc": roc_auc_score(y, test["p_raw"]),
        "pr_auc": average_precision_score(y, test["p_raw"]),
        "brier_raw": brier_score_loss(y, test["p_raw"]),
        "brier_cal": brier_score_loss(y, test["p_cal"]),
        "ece_raw": expected_calibration_error(y, test["p_raw"]),
        "ece_cal": expected_calibration_error(y, test["p_cal"]),
        "oracle_profit": oracle_profit(y, test["clv"], params),
    }
    k = max(int(0.1 * len(y)), 1)
    top = np.argsort(-test["p_raw"])[:k]
    out["lift_top10"] = float(y[top].mean() / max(y.mean(), 1e-9))
    for s in ["S1_default_0.5", "S2_f1_threshold", "S3_profit_threshold", "S4_bayes_clv", "A1_bayes_uncal", "A2_bayes_mean_clv"]:
        tgt = decide(s, val, test, params)
        out[f"profit__{s}"] = realized_profit(y, tgt, test["clv"], params)
        out[f"targeted__{s}"] = float(tgt.mean())
    out["profit__R_max_profit_rank"], out["targeted__R_max_profit_rank"] = max_profit_ranking(y, test["p_raw"], test["clv"], params)
    return out
