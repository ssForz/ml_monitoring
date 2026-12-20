"""Prometheus endpoint exposing the latest batch monitoring results."""

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest
from starlette.responses import Response

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
app = FastAPI(title="ML model monitoring", version="1.0.0")
F1 = Gauge("ml_model_f1", "F1 score of the model on the latest current batch")
REFERENCE_F1 = Gauge("ml_model_reference_f1", "F1 score on the reference batch")
POSITIVE_RATE = Gauge("ml_current_positive_rate", "Positive target rate in the latest current batch")
AGE_SHIFT = Gauge("ml_simulated_age_shift_years", "Simulated age shift in years")


def load_metrics() -> dict:
    path = ARTIFACTS / "metrics.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="Run `python -m ml_monitoring` to generate metrics first")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=503, detail=f"Could not read monitoring metrics: {exc}") from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "metrics_ready": (ARTIFACTS / "metrics.json").exists()}


@app.get("/metrics")
def metrics() -> Response:
    values = load_metrics()
    F1.set(values["current_f1"])
    REFERENCE_F1.set(values["reference_f1"])
    POSITIVE_RATE.set(values["current_positive_rate"])
    AGE_SHIFT.set(values["age_shift_years"])
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/summary")
def summary() -> dict:
    return load_metrics()
