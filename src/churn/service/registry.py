"""Tiny file-based model registry with a champion pointer (deliberately not MLflow: zero infra)."""
from __future__ import annotations
import json, os
from pathlib import Path
import joblib

ART = Path(os.getenv("CHURN_ARTIFACTS", Path(__file__).resolve().parents[3] / "artifacts"))
REG = ART / "registry.json"


def _read():
    return json.loads(REG.read_text()) if REG.exists() else {"champion": None, "versions": {}}


def save_bundle(bundle, promote: bool = True) -> str:
    ART.mkdir(parents=True, exist_ok=True)
    reg = _read(); v = f"v{len(reg['versions']) + 1:04d}"
    bundle.version = v
    joblib.dump(bundle, ART / f"{v}.joblib")
    reg["versions"][v] = dict(created_at=bundle.created_at, model=bundle.model_name, dataset=bundle.dataset, metrics=bundle.metrics)
    if promote: reg["champion"] = v
    REG.write_text(json.dumps(reg, indent=2, default=str)); return v


def promote(version: str):
    reg = _read(); assert version in reg["versions"], version
    reg["champion"] = version; REG.write_text(json.dumps(reg, indent=2))


def load_champion():
    reg = _read()
    if not reg["champion"]: raise FileNotFoundError("No champion model. Run: python scripts/train_production.py")
    return joblib.load(ART / f"{reg['champion']}.joblib")


def info() -> dict: return _read()


def save_survival(sv: dict) -> str:
    ART.mkdir(parents=True, exist_ok=True); f = ART / f"survival_{sv['dataset']}.joblib"; joblib.dump(sv, f); return str(f)


def load_survival(dataset: str):
    f = ART / f"survival_{dataset}.joblib"
    return joblib.load(f) if f.exists() else None
