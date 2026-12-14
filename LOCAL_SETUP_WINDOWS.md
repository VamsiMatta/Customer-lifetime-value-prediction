# Churn Studio — Local Windows Setup (No Cloud)

This package runs on your Windows laptop. It does not require a cloud subscription, hosted database, Docker, or a public URL.

## Recommended environment

- Windows 10/11
- Python 3.11 or 3.12 (recommended; use 64-bit Python)
- 8 GB RAM minimum; 16 GB recommended
- Internet for the one-time Python dependency installation

## First-time setup

1. Extract the complete ZIP to a normal folder, for example `C:\ChurnStudio`.
2. Install Python 3.11 or 3.12 from <https://www.python.org/downloads/>. Enable **Add Python to PATH**.
3. Double-click `setup_windows.bat` and wait for dependency installation to finish.
4. If Windows asks for permission, allow Python on **Private networks only**. The launcher binds to `127.0.0.1`, so the service is local to this computer.

The setup script creates `.venv`, installs `requirements.txt`, and trains a model only if the included model registry is missing.

## Start the app

1. Double-click `run_local.bat`.
2. Wait for the scoring cycle and API startup message.
3. Open <http://127.0.0.1:8000> in Chrome or Edge.
4. API documentation: <http://127.0.0.1:8000/docs>.
5. Keep the terminal window open. Press `Ctrl+C` in it to stop the server.

## Customer management

Open the **Customer management** section in the dashboard. Add a customer using the active model dataset fields, search existing records, edit or delete a record, and run a prediction for a saved customer. Use **Export CSV** to back up the customer directory. Customer records are stored in `data/store/customers.json` and remain on this computer.

## What is local

- FastAPI backend and interactive dashboard
- XGBoost churn scoring model and LightGBM survival/CLV model
- SHAP-based explanations for supported model predictions
- Profit-based retention targeting
- Drift checks and gated retraining workflow
- Local JSONL persistence for scoring runs and predictions
- Customer directory: create, search, edit, delete, predict saved customers, and export customer records to CSV
- CSV datasets, evaluation outputs, and model artifacts

MongoDB is optional. By default, the application uses JSONL files in `data/store/`, so you do not need MongoDB or Docker to run the included local configuration.

## Troubleshooting

- **`py` is not recognized:** reinstall Python and enable PATH, then reopen Command Prompt.
- **Dependency installation fails:** check internet access and retry `setup_windows.bat`.
- **Port 8000 is busy:** close the other process using port 8000, or change `--port 8000` in `run_local.bat` and open the matching URL.
- **No model found:** activate `.venv` and run `set PYTHONPATH=src` followed by `python scripts\train_production.py --dataset telco --model XGB`.
- **Dashboard is empty:** run `run_local.bat` again; it runs one scoring cycle before starting the API.

## Important limitations

- The dashboard is available on this laptop only; it is not a public internet website. The local customer directory is a single-user development feature, not a hardened multi-user CRM; do not store sensitive real customer information in the demo.
- Do not use the sample Telco dataset as real customer data or interpret the assumed retention economics as measured campaign outcomes.
- Back up `data/store/` and `artifacts/` if you want to preserve local prediction history and model versions.
- A full research test suite also uses optional big-data/evaluation packages from `requirements.txt`; run `python -m pytest -q` after setup to validate the full environment.
