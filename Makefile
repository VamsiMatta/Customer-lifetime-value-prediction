export PYTHONPATH := src
data:         ; python scripts/download_data.py
setup:        ; pip install -r requirements.txt && python scripts/download_data.py
test:         ; python -m pytest -q
benchmark:    ; python experiments/run_benchmark.py --repeats 2 --splits 5        # all datasets found in data/raw
analyze:      ; python experiments/analyze.py && python experiments/run_sensitivity.py && python experiments/run_fairness.py
drift:        ; python experiments/run_drift_study.py --seeds 5 --periods 10
paper-results: benchmark analyze drift
train:        ; python scripts/train_production.py --dataset telco --model XGB
api:          ; uvicorn churn.api:app --reload --port 8000
job:          ; python -m churn.scheduler --once
smoke:        ; python experiments/run_benchmark.py --synthetic --datasets telco bank orange --repeats 1 --splits 3   # wiring check ONLY
large:        ; python experiments/run_large_scale.py --n 150000 --train-customers 60000
survival:     ; python experiments/run_survival_telco.py
scale-demo:   ; python experiments/run_scale_demo.py --members 1000000
tune:         ; python experiments/tune_lightgbm.py --dataset telco --trials 40
retail:       ; python experiments/run_retail_real.py
cell2cell:    ; python experiments/run_cell2cell_protocol.py
report:       ; python experiments/make_report.py
real:         ; python scripts/download_data.py && python experiments/run_benchmark.py --datasets telco bank orange cell2cell --repeats 2 --splits 5 && python experiments/run_retail_real.py && python experiments/analyze.py && python experiments/run_sensitivity.py && python experiments/run_fairness.py && python experiments/run_cell2cell_protocol.py && python experiments/run_survival_telco.py && python experiments/make_report.py
app:          ; python scripts/train_production.py --dataset telco --model XGB && python -m churn.scheduler --once
