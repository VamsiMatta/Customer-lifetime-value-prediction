import json
from churn.service import storage


def test_jsonl_store_roundtrip_and_filters(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "JSONL", tmp_path)
    monkeypatch.delenv("MONGO_URI", raising=False)
    store = storage.Store()
    assert store.backend == "jsonl"
    rid = store.save_run({"dataset": "telco", "model_version": "v0001"}, [
        {"customer_id": "C-001", "target": True, "segment": "HIGH", "expected_value": 25.0},
        {"customer_id": "C-002", "target": False, "segment": "LOW", "expected_value": 0.0},
    ])
    assert store.latest_run_id() == rid
    assert store.run_meta(rid)["dataset"] == "telco"
    assert len(store.run_records(rid)) == 2
    assert len(store.top_targets(10, rid)) == 1
    assert len(store.list_customers(rid, segment="HIGH")) == 1
    assert len(store.list_customers(rid, query="002")) == 1
    assert store.list_runs(5)[0]["run_id"] == rid


def test_empty_jsonl_store_is_safe(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "JSONL", tmp_path)
    monkeypatch.delenv("MONGO_URI", raising=False)
    store = storage.Store()
    assert store.latest_run_id() is None
    assert store.run_records() == []
    assert store.run_meta() == {}
    assert store.list_runs() == []
    assert store.list_customers() == []
