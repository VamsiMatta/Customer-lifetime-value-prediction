# Local package validation

Validation performed against the files in this package on 25 November 2026.

- Trained and saved a Telco XGBoost production model (`v0001`). Hold-out metrics from this run: AUC 0.8434; profit 13.11 under the project's assumed cost parameters; 73.97% of oracle profit. These are dataset/run-specific experimental results, not a guarantee of business outcomes.
- Trained and saved the LightGBM survival model (228,001 customer-month training rows).
- Executed one local scoring/drift cycle against the included Telco dataset: 7,043 customers scored; 3,995 selected by the current profit-based targeting rule; drift not triggered for this run; JSONL persistence selected.
- Started the FastAPI app through its TestClient and checked `/`, `/health`, `/model`, `/summary`, `/targets`, `/schema`, and `/customers`; all returned HTTP 200. Dashboard JavaScript syntax and Python compilation checks passed.
- Tests: `20 passed, 1 skipped` when excluding `tests/test_bigdata.py`. Added API coverage for customer create/read/update/delete, saved-customer prediction, and CSV export.
- Full test collection could not complete in the authoring environment because the optional `duckdb` dependency was not installed and outbound package installation was unavailable. The Windows setup script installs all packages declared in `requirements.txt`; rerun `python -m pytest -q` after setup to run the complete suite.

Warnings: LightGBM emitted a scikit-learn feature-name warning during survival prediction; it did not fail the API tests or smoke checks. Docker and MongoDB are not required for the local JSONL configuration and were not validated here.
