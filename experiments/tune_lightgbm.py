"""Optuna (TPE) hyper-parameter search for LightGBM. Objective = validation LOG-LOSS (a proper scoring rule, so it rewards
good probabilities, which the profit rule depends on) - not accuracy.   python experiments/tune_lightgbm.py --dataset telco --trials 40"""
import argparse, json, sys
from pathlib import Path
import numpy as np, optuna
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.data import load_dataset
from churn.models import make_pipeline

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="telco"); ap.add_argument("--trials", type=int, default=40); ap.add_argument("--max-rows", type=int, default=200_000); ap.add_argument("--synthetic", action="store_true"); a = ap.parse_args()
ds = load_dataset(a.dataset, synthetic=a.synthetic); X, y = ds.X, ds.y
if len(y) > a.max_rows: idx = np.random.default_rng(0).choice(len(y), a.max_rows, replace=False); X, y = X.iloc[idx].reset_index(drop=True), y[idx]
cv = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, y)); optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    p = dict(n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50), learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
             num_leaves=trial.suggest_int("num_leaves", 4, 64, log=True), min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
             reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True), colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0), subsample=trial.suggest_float("subsample", 0.5, 1.0))
    return float(np.mean([log_loss(y[v], make_pipeline("LGBM", X.iloc[t], 0, p).fit(X.iloc[t], y[t]).predict_proba(X.iloc[v])[:, 1]) for t, v in cv]))


base = objective_base = float(np.mean([log_loss(y[v], make_pipeline("LGBM", X.iloc[t], 0).fit(X.iloc[t], y[t]).predict_proba(X.iloc[v])[:, 1]) for t, v in cv]))
st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0)); st.optimize(objective, n_trials=a.trials)
out = Path(__file__).resolve().parents[1] / "results" / f"best_params_{a.dataset}.json"; out.write_text(json.dumps(st.best_params, indent=1))
print(f"default LGBM log-loss {base:.4f} -> tuned {st.best_value:.4f} ({a.trials} trials) | saved {out}\n{st.best_params}")
