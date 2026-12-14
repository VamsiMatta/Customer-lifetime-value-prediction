# Upgrade and validation report

## Included changes

- Added a cloud deployment Blueprint for Render and a MongoDB Atlas setup guide.
- Added optional HTTP Basic authentication for the dashboard and all API routes. Configure both `DASHBOARD_USERNAME` and `DASHBOARD_PASSWORD`; `/health` remains public for hosting health checks. If both are unset, the app is public and should only be used with demo/synthetic/public sample data.
- Added persisted run browsing (`GET /runs`) and customer score browsing/filtering (`GET /customers`).
- Improved JSONL storage handling for empty stores, added unique run IDs with sub-second precision, added safe query escaping and bounded result limits.
- Improved Docker Compose MongoDB readiness checks, startup model bootstrap, initial scoring, and optional recurring scheduler profile.
- Added `.env.example`, `.dockerignore`, deployment instructions, and package data configuration for the dashboard HTML.
- Trained and included a Telco XGBoost champion plus a survival CLV artifact, and generated a demo scoring run for the included Telco sample dataset.

## Checks performed in this environment

- Python compile check: passed (`compileall` for `src`, `scripts`, and `experiments`).
- Focused automated tests: **22 passed, 1 skipped** across storage, core, API, real-data and retail tests.
- API smoke checks with the trained artifacts: `/health`, `/model`, `/summary`, `/targets`, `/runs`, `/customers`, `/schema`, and `/` all returned HTTP 200.
- Dashboard JavaScript syntax check: passed with Node.js `--check`.
- YAML parsing: `docker-compose.yml` and `render.yaml` parsed successfully.
- Startup script: Uvicorn started successfully using the included trained artifacts.

## Checks not completed / limitations

- The complete test suite could not be collected in this environment because the `duckdb` package is not installed and package installation is blocked by unavailable network access. `duckdb` is already declared in `requirements.txt`; run `pip install -r requirements.txt` and then `pytest -q` on a connected machine.
- Docker/Compose execution was not possible because Docker is not installed in this environment. YAML was parsed, but an actual container build and MongoDB container connection have not been verified here.
- A live Render deployment and MongoDB Atlas connection require the user's own accounts and credentials; these have not been created or tested. Follow `DEPLOY_CLOUD.md`.
- Five non-fatal LightGBM/scikit-learn feature-name warnings appeared during tests.
- The retention acceptance parameter and business costs remain assumptions, not measured intervention outcomes. Review `docs/CLV_EXPLAINED.md` and `results/REAL_RESULTS.md` before presenting profit estimates as observed business results.
