import pytest
from fastapi.testclient import TestClient
from churn import api
from churn.data import load_dataset, make_synthetic
from churn.lifecycle import train_bundle
from churn.profit import CostParams
from churn.service import registry
from churn.survival import train_production_survival


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "ART", tmp_path); monkeypatch.setattr(registry, "REG", tmp_path / "registry.json"); api._state.clear()
    ds = load_dataset("telco", synthetic=True, n_synth=1500); b = train_bundle(ds.X, ds.y, "XGB", 0)
    b.dataset, b.clv_scale, b.params = "telco", ds.meta["clv_scale"], CostParams(); registry.save_bundle(b)
    registry.save_survival(train_production_survival(ds, "telco", n_estimators=40, min_child_samples=30))
    return TestClient(api.app)


def _cust(seed=5):
    rec = make_synthetic("telco", 3, seed=seed).drop(columns=["Churn"]).iloc[0].to_dict()
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}


def test_health_predict_and_validation(client):
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/predict", json={"customer": _cust()}); assert r.status_code == 200, r.text
    b = r.json(); assert 0 <= b["p_cal"] <= 1 and isinstance(b["target"], bool) and b["clv_method"] == "survival" and b["clv"] > 0
    assert client.post("/predict", json={"customer": {"tenure": 3}}).status_code == 422


def test_clv_endpoint_shape_and_monotone_survival(client):
    r = client.post("/clv", json={"customer": _cust()}); assert r.status_code == 200, r.text
    c = r.json(); s = [p["survival"] for p in c["curve"]]
    assert len(s) == 25 and s[0] == 1.0 and all(a >= b - 1e-9 for a, b in zip(s, s[1:])) and c["clv"] > 0 and 0 < c["expected_months_remaining"] <= 24


def test_schema_ui_and_empty_summary(client):
    sc = client.get("/schema").json(); names = {f["name"] for f in sc["fields"]}
    assert set(sc["key_fields"]) <= names and "customerID" not in names and "Churn" not in names
    assert "Churn Studio" in client.get("/").text
    assert client.get("/summary").status_code == 200


def test_no_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "ART", tmp_path); monkeypatch.setattr(registry, "REG", tmp_path / "registry.json"); api._state.clear()
    assert TestClient(api.app).get("/health").status_code == 503


def test_optional_dashboard_basic_auth(client, monkeypatch):
    monkeypatch.setenv("DASHBOARD_USERNAME", "demo")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "strong-test-password")
    assert client.get("/").status_code == 401
    assert client.get("/health").status_code == 200
    assert client.get("/", auth=("demo", "strong-test-password")).status_code == 200
    assert client.get("/summary", auth=("demo", "wrong")).status_code == 401
