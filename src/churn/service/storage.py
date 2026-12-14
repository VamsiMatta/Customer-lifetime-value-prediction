"""Prediction store. MongoDB when reachable (docker-compose), otherwise a local JSONL file so the
project also runs with zero infrastructure. Documents are nested (reasons, segment) => a natural fit for a document DB."""
from __future__ import annotations
import json, os, uuid, re
from datetime import datetime, timezone
from pathlib import Path

JSONL = Path(os.getenv("CHURN_STORE_DIR", Path(__file__).resolve().parents[3] / "data" / "store"))


class Store:
    def __init__(self):
        self.mongo = None
        uri = os.getenv("MONGO_URI")
        if uri:
            try:
                from pymongo import MongoClient
                c = MongoClient(uri, serverSelectionTimeoutMS=1500); c.admin.command("ping")
                self.mongo = c[os.getenv("MONGO_DB", "churn")]
                self.mongo.predictions.create_index([("run_id", 1), ("expected_value", -1)])
            except Exception as e:  # noqa
                print(f"[store] Mongo unavailable ({e.__class__.__name__}); falling back to JSONL")
        JSONL.mkdir(parents=True, exist_ok=True)

    @property
    def backend(self): return "mongodb" if self.mongo is not None else "jsonl"

    def save_run(self, run: dict, records: list[dict]) -> str:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "-" + uuid.uuid4().hex[:8]; run = {**run, "run_id": run_id}
        recs = [{**r, "run_id": run_id} for r in records]
        if self.mongo is not None:
            self.mongo.runs.insert_one(dict(run))
            if recs: self.mongo.predictions.insert_many([dict(r) for r in recs])
        else:
            with open(JSONL / "runs.jsonl", "a") as f: f.write(json.dumps(run, default=str) + "\n")
            with open(JSONL / "predictions.jsonl", "a") as f:
                for r in recs: f.write(json.dumps(r, default=str) + "\n")
        return run_id

    def latest_run_id(self):
        if self.mongo is not None:
            d = self.mongo.runs.find_one(sort=[("run_id", -1)]); return d and d["run_id"]
        p = JSONL / "runs.jsonl"
        if not p.exists(): return None
        lines = [line for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        return json.loads(lines[-1])["run_id"] if lines else None

    def top_targets(self, limit: int = 20, run_id: str | None = None) -> list[dict]:
        run_id = run_id or self.latest_run_id()
        if run_id is None: return []
        limit = max(1, min(int(limit), 500))
        if self.mongo is not None:
            return list(self.mongo.predictions.find({"run_id": run_id, "target": True}, {"_id": 0}).sort("expected_value", -1).limit(limit))
        p = JSONL / "predictions.jsonl"
        if not p.exists(): return []
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r["run_id"] == run_id and r["target"]]
        return sorted(rows, key=lambda r: -r["expected_value"])[:limit]

    def run_meta(self, run_id: str | None = None) -> dict:
        run_id = run_id or self.latest_run_id()
        if run_id is None: return {}
        if self.mongo is not None: return self.mongo.runs.find_one({"run_id": run_id}, {"_id": 0}) or {}
        p = JSONL / "runs.jsonl"
        if not p.exists(): return {}
        for l in reversed(p.read_text(encoding="utf-8").splitlines()):
            d = json.loads(l)
            if d["run_id"] == run_id: return d
        return {}

    def run_records(self, run_id: str | None = None) -> list[dict]:
        run_id = run_id or self.latest_run_id()
        if run_id is None: return []
        if self.mongo is not None: return list(self.mongo.predictions.find({"run_id": run_id}, {"_id": 0}))
        p = JSONL / "predictions.jsonl"
        if not p.exists(): return []
        return [r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r["run_id"] == run_id]


    def list_runs(self, limit: int = 20) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        if self.mongo is not None:
            return list(self.mongo.runs.find({}, {"_id": 0}).sort("run_id", -1).limit(limit))
        p = JSONL / "runs.jsonl"
        if not p.exists(): return []
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        return list(reversed(rows[-limit:]))

    def list_customers(self, run_id: str | None = None, limit: int = 100, segment: str | None = None, query: str | None = None) -> list[dict]:
        run_id = run_id or self.latest_run_id()
        if not run_id: return []
        limit = max(1, min(int(limit), 500))
        if self.mongo is not None:
            filt = {"run_id": run_id}
            if segment: filt["segment"] = segment.upper()
            if query: filt["customer_id"] = {"$regex": re.escape(query), "$options": "i"}
            return list(self.mongo.predictions.find(filt, {"_id": 0}).sort("expected_value", -1).limit(limit))
        rows = self.run_records(run_id)
        if segment: rows = [r for r in rows if str(r.get("segment", "")).upper() == segment.upper()]
        if query: rows = [r for r in rows if query.lower() in str(r.get("customer_id", "")).lower()]
        return sorted(rows, key=lambda r: float(r.get("expected_value", 0)), reverse=True)[:limit]
