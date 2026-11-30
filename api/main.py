"""Network Intrusion Detection API (FastAPI + ONNX Runtime).

Send network flows (NFStream / NFS-2023-TE features) and get, for each flow, the predicted
class (BENIGN or one of 14 attack types) with its confidence.

Run locally:  uvicorn api.main:app --reload   ->  http://localhost:8000/docs
"""
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "nids_xgboost.onnx"))
META = json.loads((MODEL_PATH.parent / "metadata.json").read_text())
FEATURES, CLASSES = META["features"], META["classes"]
MAX_FLOWS = 100_000

session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])

app = FastAPI(
    title="Network Intrusion Detection API",
    description=(
        "Classifies network flows as **BENIGN** or one of **14 attack types** (DoS, DDoS, port scan, "
        "brute force, web attacks, botnet, infiltration, Heartbleed) with an XGBoost model trained on "
        f"NFS-2023-TE (hold-out accuracy {META['holdout_accuracy']:.3f}, macro-F1 {META['holdout_macro_f1']:.3f}).\n\n"
        "Paper: H. Louati, Y. Al Mtawa, *Enhancing Network Security: Machine Learning Meets Anomaly Detection*, IEEE IWCMC 2025."
    ),
    version="1.0.0",
)


class FlowPrediction(BaseModel):
    index: int = Field(description="Position of the flow in the request")
    label: str
    confidence: float
    is_attack: bool


class PredictionResponse(BaseModel):
    n_flows: int
    n_attacks: int
    summary: dict[str, int] = Field(description="Number of flows per predicted class")
    predictions: list[FlowPrediction]
    inference_ms: float


class FlowsRequest(BaseModel):
    flows: list[dict[str, float]] = Field(
        description="One object per flow, with the model's feature names as keys (see GET /model). "
                    "Extra keys are ignored; missing features cause a 422 error.")


def _classify(df: pd.DataFrame, attacks_only: bool = False) -> PredictionResponse:
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise HTTPException(422, f"Missing {len(missing)} feature(s), e.g. {missing[:5]}. See GET /model.")
    if len(df) > MAX_FLOWS:
        raise HTTPException(413, f"At most {MAX_FLOWS:,} flows per request")
    x = df[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(np.float32)
    t0 = time.perf_counter()
    proba = session.run(None, {"flows": x})[1]
    ms = (time.perf_counter() - t0) * 1000
    best = proba.argmax(1)
    labels = [CLASSES[i] for i in best]
    conf = proba[np.arange(len(best)), best]
    summary = pd.Series(labels).value_counts().to_dict()
    preds = [FlowPrediction(index=i, label=lab, confidence=round(float(c), 4), is_attack=lab != "BENIGN")
             for i, (lab, c) in enumerate(zip(labels, conf)) if not attacks_only or lab != "BENIGN"]
    return PredictionResponse(n_flows=len(df), n_attacks=sum(lab != "BENIGN" for lab in labels),
                              summary=summary, predictions=preds, inference_ms=round(ms, 1))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return f"""<html><head><title>Network Intrusion Detection API</title>
<style>body{{font-family:system-ui;max-width:720px;margin:40px auto;padding:0 16px;line-height:1.5}}code{{background:#f2f2f2;padding:2px 4px;border-radius:4px}}</style></head>
<body><h1>🛡️ Network Intrusion Detection API</h1>
<p>XGBoost model classifying network flows into BENIGN or 14 attack types (hold-out accuracy {META['holdout_accuracy']:.1%}, macro-F1 {META['holdout_macro_f1']:.3f}).</p>
<ul><li><a href="/docs"><b>Interactive API docs</b></a> (try the endpoints in your browser)</li>
<li><code>POST /predict/csv</code>: upload a flow CSV (NFStream format)</li>
<li><code>POST /predict</code>: send flows as JSON</li>
<li><a href="/model"><code>GET /model</code></a>: features and classes</li>
<li>Visual demo: <a href="https://huggingface.co/spaces/hanenlouati/network-intrusion-detection">Hugging Face Space</a></li>
<li>Code and paper: <a href="https://github.com/Hanenlouati/network-intrusion-detection">GitHub</a></li></ul></body></html>"""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model")
def model_info():
    return {"model": META.get("model", "XGBoost"), "classes": CLASSES, "features": FEATURES,
            "holdout_accuracy": META["holdout_accuracy"], "holdout_macro_f1": META["holdout_macro_f1"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: FlowsRequest, attacks_only: bool = Query(False, description="Return only flows predicted as attacks")):
    if not req.flows:
        raise HTTPException(422, "No flows given")
    return _classify(pd.DataFrame(req.flows), attacks_only)


@app.post("/predict/csv", response_model=PredictionResponse)
async def predict_csv(file: UploadFile = File(..., description="CSV of flows in NFStream / NFS-2023-TE format"),
                      attacks_only: bool = Query(True, description="Return only flows predicted as attacks")):
    try:
        df = pd.read_csv(io.BytesIO(await file.read()), low_memory=False)
    except Exception:
        raise HTTPException(400, "Could not read the file as CSV")
    return _classify(df, attacks_only)
