#!/bin/sh
set -eu
export PYTHONPATH="${PYTHONPATH:-src}"
export CHURN_ARTIFACTS="${CHURN_ARTIFACTS:-artifacts}"
export CHURN_STORE_DIR="${CHURN_STORE_DIR:-data/store}"
if [ ! -s "$CHURN_ARTIFACTS/registry.json" ]; then
  echo "No registered model found; training the default Telco champion..."
  python scripts/train_production.py --dataset telco --model XGB
fi
if [ "${CHURN_RUN_INITIAL_SCORE:-1}" = "1" ]; then
  python -m churn.scheduler --once
fi
exec uvicorn churn.api:app --host 0.0.0.0 --port "${PORT:-8000}"
