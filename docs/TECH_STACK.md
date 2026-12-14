# Languages, tools and why they were chosen

## Languages
| Language | Where | Why |
|---|---|---|
| **Python 3.11/3.12** | all modelling, experiments, API, scheduler | The standard language of data science; every library below is Python-first. |
| **SQL (DuckDB dialect)** | `src/churn/bigdata/kkbox.py` | Window/aggregate logic over hundreds of millions of event rows is clearest and fastest in SQL; runs out-of-core. |
| **JavaScript (vanilla, ES2020)** | `src/churn/ui/index.html` | Dashboard logic with no build step or dependencies, so it works offline and ships inside the Python package. |
| **HTML5 + CSS3** | same file | Layout, colour theme (CSS variables, automatic dark mode), inline-SVG charts (gauge, histogram, survival curve) - no chart library needed. |
| **YAML / Dockerfile / Makefile / Bash** | `docker-compose.yml`, `Dockerfile`, `Makefile` | Reproducible deployment and one-command experiment runs. |
| **LaTeX** (for the paper) | IEEE conference template (Overleaf) | Required format for IEEE submissions; `results/table2_profit.tex` is generated for it. |

## Data & machine learning
| Tool | Role | Why this one |
|---|---|---|
| **NumPy / pandas 2** | arrays, tables | Foundation; pandas 3 string dtype handled in `features.py`. |
| **scikit-learn** | preprocessing, CV, LR/RF/MLP baselines, isotonic/Platt calibration, metrics | De-facto standard; guarantees fair, leakage-free pipelines (`Pipeline`, `ColumnTransformer`). |
| **XGBoost** | main classifier for SHAP explanations | Strong tabular accuracy, fast TreeSHAP support. |
| **LightGBM** | classifier + the **hazard (survival) model** | Fastest gradient boosting on millions of rows, native categorical handling, low memory - the engine of the large-scale work. |
| **Optuna (TPE)** | hyper-parameter tuning (`experiments/tune_lightgbm.py`) | Bayesian search; objective is log-loss because the profit rule needs good *probabilities*. |
| **lifelines** | Kaplan-Meier, Cox PH baseline, concordance index | Classical survival baselines to compare against - reviewers expect them. |
| **SHAP** | per-customer reason codes → retention actions | Theoretically grounded, exact for trees. |
| **SciPy / statsmodels** | Friedman test, Holm correction, Nadeau-Bengio test | Correct inference for repeated cross-validation. |
| **Matplotlib** | publication figures | Reproducible PNGs for the paper. |

## Big-data engineering
| Tool | Role |
|---|---|
| **DuckDB** | Streams multi-GB CSV/Parquet from disk with a memory cap (1 M members / 56 M event rows in 48 s on one core, 2 GB RAM). Zero infrastructure - the right size of tool before Spark. |
| **Apache Parquet (PyArrow)** | Compact columnar feature store (zstd). |
| *(scale-out path)* Polars / Spark | Same SQL ports to Spark SQL if data outgrows one machine; not needed at this scale. |

## Serving & operations
| Tool | Role | Why |
|---|---|---|
| **FastAPI + Uvicorn + Pydantic** | REST API (`/predict`, `/clv`, `/schema`, `/summary`, `/targets`) and dashboard host | Async, typed, auto-generated OpenAPI docs at `/docs`. |
| **MongoDB (PyMongo)** | stores nested prediction documents (reasons, segments) | Document model fits variable-length reason lists; automatic JSONL fallback so the project runs with zero infrastructure. |
| **APScheduler** | nightly job: drift check → gated retrain → score → store → alert | Pure-Python cron, no extra service. |
| **Slack webhook / SMTP** | alerts | Webhook first, e-mail as fallback. |
| **Docker + Compose** | api + scheduler + mongo | One-command reproducible deployment (not exercised in the authoring sandbox). |
| **joblib + JSON registry** | model versions + champion pointer | Deliberately minimal; swap for MLflow when a team needs UI/lineage. |
| **pytest + httpx/TestClient** | 15 automated tests | Profit maths, calibration, drift, survival invariants, DuckDB leakage, API contract. |

## Methods implemented (what is original vs standard)
Standard building blocks: gradient boosting, isotonic calibration, SHAP, PSI drift, Cox PH, T-/S-learner uplift, doubly-robust estimation.
The project's **contributions are in how they are combined and evaluated** (verify against your literature review before claiming novelty):
1. closed-form customer-specific profit threshold on calibrated probabilities;
2. discrete-time **survival CLV** replacing assumed revenue proxies, validated against simulated ground truth;
3. uplift ΔCLV targeting with a **doubly-robust, randomised-hold-out cutoff** (no assumed acceptance rate);
4. hybrid PSI-or-performance retraining trigger with champion/challenger gate;
5. a large-scale simulator with **known CLV and potential outcomes** for policy evaluation.
