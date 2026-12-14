# Churn Studio: cost-sensitive, explainable, drift-aware churn + customer-lifetime-value framework (real data)

An end-to-end project: **real public datasets -> verified download -> leakage-safe features -> models -> profit-based decisions ->
statistical evaluation -> REST API + dashboard + scheduler**. Everything reported in `results/REAL_RESULTS.md` comes from real data
(a clearly-labelled synthetic simulator is used only for tests and the uplift study).

## One-command path
```bash
pip install -r requirements.txt
python scripts/download_data.py      # downloads + VERIFIES all real datasets (shape, churn rate, checksums) -> data/DATA_MANIFEST.json
make real                            # benchmark -> analysis/stats -> sensitivity -> fairness -> retail (time-stamped) -> Cell2Cell protocol -> survival -> report
make test                            # 21 tests
make app                             # train production model (+ survival CLV) -> nightly job once -> then: make api  ->  http://localhost:8000
```

## Real datasets (details and caveats in `docs/DATASETS.md`)
| Dataset | Size | What it adds |
|---|---|---|
| Telco (IBM sample) | 7,043 | classic benchmark; tenure -> survival CLV; dashboard demo |
| Bank (Kaggle) | 10,000 | demographics -> fairness audit; strong non-linear signal |
| Orange/BigML | 3,333 | small telecom benchmark |
| **Cell2Cell** (Duke/Teradata, real carrier) | 71,047 | 40k *oversampled* + 31k *natural* (1.96 % churn): tests base-rate correction |
| **UCI Online Retail** | 541,909 transaction lines | **time-stamped**: forward-chaining churn, **CLV vs actual spend**, **real temporal drift** |

## What the real data show (copied from `results/REAL_RESULTS.md`; re-generate with `make report`)
* **Profit-based decisions beat accuracy-based ones everywhere.** XGBoost, profit as % of a perfect classifier: default-0.5 rule 47/50/72/53 % (Bank/Telco/Orange/Retail) vs the proposed calibrated Bayes rule 67/74/79/90 %. The F1-tuned threshold is significantly worse on Bank (Holm p = 0.006) and Telco (p = 0.031).
* **The proposed rule vs a *tuned* global profit threshold is NOT uniformly better.** Significantly better only on Telco (p = 0.019); a tie on Retail; slightly worse on Orange (wins 25 % of cost settings). Its advantage is a closed form that needs no threshold tuning, and it helps most when CLV varies and ranking is strong.
* **Cell2Cell deployment protocol (real):** models trained on the oversampled data and deployed naively lose GBP 3.6-9.8 per customer; with prior-shift correction calibration error falls from ~0.43 to ~0.0003 and the rule stops losing money (it earns ~0: signal is weak at a 2 % base rate, AUC ~0.67).
* **Online Retail CLV vs actual next-90-day spend:** LightGBM Tweedie Spearman 0.535, hurdle 0.527, BG/NBD+Gamma-Gamma 0.509, naive last-90-day spend 0.480; all capture 57-59 % of revenue in the top decile (perfect ranking: 68 %). All under-predict (holiday season).
* **Real drift:** retail 90-day churn moved 43 % -> 51 % -> 44 % across the year; PSI is dominated by mechanically-ageing features (tenure), and *static beat monthly retraining* over the 3 test months, so naive drift triggers cause false alarms.
* **Telco survival:** C-index 0.852 (LightGBM hazard) vs 0.863 (Cox); good calibration to 24 months, pessimistic beyond ~36. Dropping tenure from a snapshot classifier costs 0.024 AUC.
* Models: gradient boosting ranks best overall (XGBoost mean rank 1.9 of 5), but logistic regression wins on Telco and the MLP is unstable on small Orange.

## Pipeline
| Stage | Script |
|---|---|
| verified data download | `scripts/download_data.py` |
| 5 models x 4 tabular datasets, 2x5 repeated CV, validation-fold calibration | `experiments/run_benchmark.py` |
| time-stamped retail: churn, CLV, real drift (forward-chaining) | `experiments/run_retail_real.py` |
| Cell2Cell oversampled -> natural deployment + prior shift | `experiments/run_cell2cell_protocol.py` |
| metrics, ablations, significance (Nadeau-Bengio + Holm, Friedman), figures | `experiments/analyze.py` |
| robustness to assumed gamma / offer / contact cost | `experiments/run_sensitivity.py` |
| fairness audit | `experiments/run_fairness.py` |
| survival CLV on Telco vs Cox | `experiments/run_survival_telco.py` |
| Optuna tuning | `experiments/tune_lightgbm.py` |
| results -> markdown report | `experiments/make_report.py` |
| *synthetic* simulator (uplift/CLV ground truth), *synthetic* scale demo | `experiments/run_large_scale.py`, `run_scale_demo.py` |

## Application
`src/churn/api.py` (FastAPI: `/predict /clv /schema /summary /targets`, dashboard at `/`), `src/churn/scheduler.py` (nightly drift check -> gated retrain -> score -> MongoDB/JSONL -> Slack/SMTP alert), `docs/CLV_EXPLAINED.md`, `docs/TECH_STACK.md`.
The served model is trained on **Telco** (the only dataset here with a tenure clock for survival CLV).

## Honest limitations
1. **Retention effect is assumed.** No dataset contains a randomised retention campaign, so profit uses an assumed acceptance rate (gamma = 0.3), offer cost 10, contact cost 1 (see sensitivity). Uplift was only studied in the synthetic simulator.
2. **CLV is a proxy** for Telco/Bank/Orange/Cell2Cell; only Retail has real future spend (90-day horizon, one seasonal year).
3. Provenance differs by dataset (see `docs/DATASETS.md`); only Cell2Cell is clearly documented operational data.
4. Retail has 3 forward test months: results are descriptive; significance tests there have almost no power.
5. KKBox (millions of members) is supported by a tested DuckDB pipeline but has **not** been run on the real download.
6. Docker Compose and the dashboard's visual rendering were not tested in the authoring environment (API endpoints and JS syntax were).

## Cloud deployment and customer browsing

The project includes a Render Blueprint (`render.yaml`) and MongoDB Atlas deployment guide (`DEPLOY_CLOUD.md`). Cloud credentials are optional; local JSONL storage remains available when `MONGO_URI` is unset or MongoDB cannot be reached. Do not commit `.env` or cloud credentials.

Additional API endpoints: `GET /runs` lists recent scoring runs and `GET /customers` browses saved customer scores with optional `run_id`, `segment`, `q`, and `limit` filters. See `DEPLOY_CLOUD.md` for local setup, Atlas configuration, deployment, and health checks.
