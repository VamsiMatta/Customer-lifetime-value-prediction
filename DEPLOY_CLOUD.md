# Cloud deployment (Render + MongoDB Atlas)

This project can run locally without cloud credentials. Cloud deployment is optional.

## 1. Create the database

1. Create a MongoDB Atlas cluster and a database user.
2. In Atlas Network Access, allow the outbound connections from your hosting provider. For a student demo, `0.0.0.0/0` is the simplest setup, but it exposes the database endpoint to the internet; use a strong unique password and least-privilege database user. Prefer provider static outbound IP allowlisting where available.
3. Copy the application's connection string. Replace the password placeholder and use the database name `churn`, for example `mongodb+srv://USER:PASSWORD@CLUSTER.mongodb.net/churn?retryWrites=true&w=majority`.

## 2. Deploy the application

1. Push this repository to your own GitHub account.
2. In Render, choose **New + → Blueprint** and select the repository containing `render.yaml`.
3. Set the `MONGO_URI` secret when prompted. Do not commit it to GitHub.
4. Render installs the requirements and trains the Telco champion during the build. The first build can take several minutes.
5. On startup, the service performs one scoring run and then starts FastAPI. Open the Render URL; `/health` should return `status: ok` and `storage: mongodb`.

The free web service may sleep when idle and can have cold starts. Its local filesystem is ephemeral. MongoDB Atlas is therefore the persistent store for prediction runs. Model artifacts are generated during each build; retraining on deployment increases build time.

## 3. Security notes

Set both `DASHBOARD_USERNAME` and `DASHBOARD_PASSWORD` in the hosting provider environment. If both are set, the dashboard and API require HTTP Basic authentication; `/health` remains public for the host health check. If both are unset, the app is public, which is acceptable only for synthetic/demo data. Do not upload real customer data to a public unauthenticated demo. Use a strong unique password and rotate it if exposed.

## 4. Verify deployment

- `GET /health` — model and storage health.
- `GET /model` — deployed model metadata and metrics.
- `GET /summary` — latest scoring summary.
- `GET /targets?limit=20` — recommended retention targets.
- `GET /runs?limit=20` — recent scoring runs.
- `GET /customers?limit=100` — saved customer scores.
- `GET /docs` — interactive API documentation.

A healthy HTTP response alone does not prove business assumptions are valid. Review `docs/CLV_EXPLAINED.md` and `results/REAL_RESULTS.md` before presenting financial estimates as actual outcomes.

## 5. Local Docker run (no cloud account required)

Docker Compose starts MongoDB and the API. The startup script trains a Telco model if no champion exists, performs an initial scoring run, and launches the dashboard.

```bash
docker compose up --build
```

Open `http://localhost:8000`. To also run the recurring scheduler in a separate container, use `docker compose --profile scheduler up --build`. The scheduler shares the mounted model-artifact directory with the API.

## 6. Local Python run (no cloud account required)

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Windows: copy .env.example .env
python scripts/train_production.py --dataset telco --model XGB
python -m churn.scheduler --once
uvicorn churn.api:app --reload --port 8000
```

Set `PYTHONPATH=src` before running commands if the package is not installed. Alternatively install the project with `pip install -e .`.
