"""Local REST service + dashboard.   uvicorn churn.api:app --reload --port 8000   ->  http://localhost:8000"""
from __future__ import annotations
import os, hmac, base64
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, PlainTextResponse
import csv, io
from pydantic import BaseModel, Field
from .data import prepare_features
from .explain import Explainer
from .service import core, registry
from .service.storage import Store
from .service.customer_store import CustomerStore
from .survival import clv_for

app = FastAPI(title="Churn decision service", version="0.2.0")

@app.middleware("http")
async def optional_dashboard_auth(request, call_next):
    """Optional HTTP Basic protection for public demos; configure BOTH env vars to enable."""
    username, password = os.getenv("DASHBOARD_USERNAME"), os.getenv("DASHBOARD_PASSWORD")
    if request.url.path == "/health" or not (username and password):
        return await call_next(request)
    auth = request.headers.get("authorization", "")
    if auth.startswith("Basic "):
        try:
            decoded = base64.b64decode(auth[6:].strip()).decode("utf-8")
            req_user, req_pass = decoded.split(":", 1)
            if hmac.compare_digest(req_user, username) and hmac.compare_digest(req_pass, password):
                return await call_next(request)
        except Exception:
            pass
    return PlainTextResponse("Unauthorized", status_code=401, headers={"WWW-Authenticate": "Basic"})
_state: dict = {}
UI = Path(__file__).parent / "ui" / "index.html"
KEY_FIELDS = {"telco": ["tenure", "MonthlyCharges", "Contract", "InternetService", "TechSupport", "PaymentMethod", "SeniorCitizen", "PaperlessBilling"]}


def _load():
    info = registry.info()
    if "bundle" not in _state or _state.get("version") != info["champion"]:
        b = registry.load_champion()
        _state.update(version=info["champion"], bundle=b, survival=registry.load_survival(b.dataset),
                      explainer=Explainer(b, b.dataset) if b.model_name in ("XGB", "LGBM", "RF") else None)
    return _state["bundle"], _state["explainer"], _state["survival"]


class One(BaseModel):
    customer: dict = Field(..., description="Raw customer record with the dataset's original column names")
    explain: bool = True


class Many(BaseModel):
    customers: list[dict]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def ui(): return UI.read_text(encoding="utf-8")


@app.get("/health")
def health():
    try: b, _, sv = _load(); return {"status": "ok", "model_version": b.version, "dataset": b.dataset, "clv_method": "survival" if sv else "proxy"}
    except FileNotFoundError as e: raise HTTPException(503, str(e))


@app.get("/model")
def model_info():
    b, _, sv = _load(); return {"version": b.version, "model": b.model_name, "dataset": b.dataset, "cost_params": b.params.as_dict(),
                                "metrics": b.metrics, "clv": {"method": "survival" if sv else "proxy", **({k: sv[k] for k in ("margin_rate", "horizon", "discount")} if sv else {})},
                                "registry": registry.info()}


@app.get("/schema")
def schema():
    """Feature description so the UI can build its form for whatever dataset is deployed."""
    b, _, _ = _load(); ref = b.reference; fields = []
    for c in ref.columns:
        if pd.api.types.is_numeric_dtype(ref[c]) and not pd.api.types.is_bool_dtype(ref[c]):
            fields.append(dict(name=c, type="number", default=float(ref[c].median()), min=float(ref[c].min()), max=float(ref[c].max()), integer=bool((ref[c].dropna() % 1 == 0).all())))
        else:
            vc = ref[c].astype(str).value_counts(); fields.append(dict(name=c, type="select", options=list(vc.index), default=str(vc.index[0])))
    return {"dataset": b.dataset, "key_fields": KEY_FIELDS.get(b.dataset, [f["name"] for f in fields][:8]), "fields": fields}


@app.post("/predict")
def predict(req: One):
    b, ex, sv = _load()
    try: return core.score(b, pd.DataFrame([req.customer]), ex if req.explain else None, survival=sv)[0]
    except KeyError as e: raise HTTPException(422, f"Missing field {e}")


@app.post("/predict/batch")
def predict_batch(req: Many):
    b, _, sv = _load()
    try: return core.score(b, pd.DataFrame(req.customers), None, survival=sv)
    except KeyError as e: raise HTTPException(422, f"Missing field {e}")


@app.post("/clv")
def clv(req: One):
    """Predicted remaining customer lifetime: survival curve + discounted margin (see docs/CLV_EXPLAINED.md)."""
    b, _, sv = _load()
    if sv is None: raise HTTPException(501, "No survival model for this dataset; CLV falls back to a revenue proxy. Run scripts/train_production.py with telco.")
    try: X = prepare_features(pd.DataFrame([req.customer]), b.dataset)[list(b.reference.columns)]
    except KeyError as e: raise HTTPException(422, f"Missing field {e}")
    v, S, margin = clv_for(sv, X); H = sv["horizon"]
    return {"clv": float(v[0]), "horizon_months": H, "margin_per_month": float(margin[0]), "expected_months_remaining": float(S[0, 1:H + 1].sum()),
            "median_survival_month": next((k for k in range(1, H + 1) if S[0, k] < 0.5), None), "monthly_discount": sv["discount"],
            "curve": [{"month": k, "survival": float(S[0, k])} for k in range(0, H + 1)],
            "assumptions": {"margin_rate": sv["margin_rate"], "horizon": H, "discount": sv["discount"], "tenure_months": float(X[sv["time_col"]].iloc[0])}}


@app.get("/targets")
def targets(limit: int = 20):
    st = Store(); return {"backend": st.backend, "run_id": st.latest_run_id(), "customers": st.top_targets(limit)}


@app.get("/summary")
def summary():
    st = Store(); rid = st.latest_run_id()
    if rid is None: return {"run_id": None}
    recs = st.run_records(rid); meta = st.run_meta(rid); n = max(len(recs), 1)
    seg = Counter(r["segment"] for r in recs); tg = [r for r in recs if r["target"]]
    why = Counter(x["feature"] for r in tg for x in r.get("reasons", [])[:3])
    hist = np.histogram([r["p_cal"] for r in recs], bins=10, range=(0, 1))[0].tolist()
    return {"run_id": rid, "n_scored": len(recs), "n_targeted": len(tg), "targeted_pct": 100 * len(tg) / n, "segments": dict(seg),
            "expected_profit_total": float(sum(r["expected_value"] for r in tg)), "avg_clv": float(np.mean([r["clv"] for r in recs])) if recs else 0.0,
            "clv_method": recs[0].get("clv_method") if recs else None, "top_drivers": why.most_common(6), "risk_histogram": hist,
            "drift": meta.get("drift"), "retrain": meta.get("retrain"), "model_version": meta.get("model_version"), "alert": meta.get("alert")}


# ----------------------------- customer management -----------------------------
class CustomerIn(BaseModel):
    customer: dict = Field(..., description="Raw customer fields using the active dataset schema")

class CustomerPatch(BaseModel):
    customer: dict = Field(..., description="Fields to update")


def _validate_customer(raw: dict) -> dict:
    """Validate incoming raw customer fields by running the production feature pipeline."""
    b, _, _ = _load()
    try:
        # The ID is stored separately and re-attached only for prediction.
        frame = pd.DataFrame([{k: v for k, v in raw.items() if k != "customer_id"}])
        X = prepare_features(frame, b.dataset)
        missing = [c for c in b.reference.columns if c not in X.columns]
        if missing:
            raise HTTPException(422, f"Missing required customer fields: {', '.join(missing)}")
        return raw
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(422, f"Invalid customer record: {e}")


@app.get("/customers")
def list_customers(q: str = "", limit: int = 500):
    rows = CustomerStore().list(q=q, limit=limit)
    return {"count": len(rows), "customers": rows}


@app.post("/customers", status_code=201)
def create_customer(req: CustomerIn):
    raw = _validate_customer(req.customer)
    try:
        return CustomerStore().create(raw)
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.get("/customers/export.csv")
def export_customers():
    rows = CustomerStore().list(limit=2000)
    if not rows: raise HTTPException(404, "No customers to export")
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    buf = io.StringIO(); writer = csv.DictWriter(buf, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=churn_customers.csv"})


@app.get("/customers/{customer_id}")
def get_customer(customer_id: str):
    row = CustomerStore().get(customer_id)
    if row is None: raise HTTPException(404, "Customer not found")
    return row


@app.patch("/customers/{customer_id}")
def update_customer(customer_id: str, req: CustomerPatch):
    current = CustomerStore().get(customer_id)
    if current is None: raise HTTPException(404, "Customer not found")
    merged = {**{k: v for k, v in current.items() if k not in ("created_at", "updated_at", "customer_id")}, **req.customer}
    _validate_customer(merged)
    row = CustomerStore().update(customer_id, req.customer)
    return row


@app.delete("/customers/{customer_id}")
def delete_customer(customer_id: str):
    if not CustomerStore().delete(customer_id): raise HTTPException(404, "Customer not found")
    return {"deleted": True, "customer_id": customer_id}


@app.post("/customers/{customer_id}/predict")
def predict_saved_customer(customer_id: str):
    row = CustomerStore().get(customer_id)
    if row is None: raise HTTPException(404, "Customer not found")
    b, ex, sv = _load()
    raw = {k: v for k, v in row.items() if k not in ("customer_id", "created_at", "updated_at")}
    id_col = {"telco": "customerID", "bank": "CustomerId"}.get(b.dataset)
    if id_col and id_col not in raw: raw[id_col] = customer_id
    try:
        result = core.score(b, pd.DataFrame([raw]), ex, survival=sv)[0]
        result["customer_id"] = customer_id
        return result
    except KeyError as e:
        raise HTTPException(422, f"Missing field {e}")

