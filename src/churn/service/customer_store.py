"""Small persistent customer master for the local-first application.

Uses atomic JSON writes so the app works without MongoDB or cloud services.
"""
from __future__ import annotations
import json, os, tempfile, threading
from pathlib import Path
from uuid import uuid4

_STORE_DIR = Path(os.getenv("CHURN_STORE_DIR", Path(__file__).resolve().parents[3] / "data" / "store"))
_FILE = _STORE_DIR / "customers.json"
_LOCK = threading.RLock()

class CustomerStore:
    def _read(self) -> list[dict]:
        if not _FILE.exists():
            return []
        try:
            data = json.loads(_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            raise RuntimeError(f"Customer database is unreadable: {_FILE}")

    def _write(self, rows: list[dict]) -> None:
        _STORE_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix="customers_", suffix=".tmp", dir=_STORE_DIR)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2, default=str)
            os.replace(tmp, _FILE)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def list(self, q: str = "", limit: int = 500) -> list[dict]:
        with _LOCK:
            rows = self._read()
        if q:
            needle = q.casefold()
            rows = [r for r in rows if needle in json.dumps(r, ensure_ascii=False, default=str).casefold()]
        rows.sort(key=lambda r: r.get("updated_at", ""), reverse=True)
        return rows[:max(1, min(limit, 2000))]

    def get(self, customer_id: str) -> dict | None:
        with _LOCK:
            return next((r for r in self._read() if r["customer_id"] == customer_id), None)

    def create(self, customer: dict) -> dict:
        from datetime import datetime, timezone
        with _LOCK:
            rows = self._read()
            cid = str(customer.get("customer_id") or f"CUS-{uuid4().hex[:10].upper()}")
            if any(r["customer_id"] == cid for r in rows):
                raise ValueError("A customer with this ID already exists")
            now = datetime.now(timezone.utc).isoformat()
            row = {**customer, "customer_id": cid, "created_at": now, "updated_at": now}
            rows.append(row); self._write(rows)
            return row

    def update(self, customer_id: str, changes: dict) -> dict | None:
        from datetime import datetime, timezone
        with _LOCK:
            rows = self._read()
            for i, row in enumerate(rows):
                if row["customer_id"] == customer_id:
                    updated = {**row, **changes, "customer_id": customer_id, "updated_at": datetime.now(timezone.utc).isoformat()}
                    rows[i] = updated; self._write(rows); return updated
            return None

    def delete(self, customer_id: str) -> bool:
        with _LOCK:
            rows = self._read(); kept = [r for r in rows if r["customer_id"] != customer_id]
            if len(kept) == len(rows): return False
            self._write(kept); return True
