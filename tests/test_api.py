"""API tests (run with: pytest). They use the real ONNX model and the demo sample flows."""
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from api.main import CLASSES, FEATURES, app

client = TestClient(app)
SAMPLE = Path(__file__).parent.parent / "web/samples/friday_ddos_bot.csv"


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info():
    info = client.get("/model").json()
    assert info["classes"] == CLASSES and info["features"] == FEATURES
    assert "BENIGN" in CLASSES and len(CLASSES) == 15


def test_predict_csv_matches_labels():
    with open(SAMPLE, "rb") as f:
        r = client.post("/predict/csv?attacks_only=false", files={"file": ("flows.csv", f, "text/csv")})
    assert r.status_code == 200
    data = r.json()
    labels = pd.read_csv(SAMPLE)["label"].tolist()
    assert data["n_flows"] == len(labels) == len(data["predictions"])
    accuracy = sum(p["label"] == y for p, y in zip(data["predictions"], labels)) / len(labels)
    assert accuracy > 0.95  # held-out sample flows: the model never trained on them


def test_predict_json():
    flows = pd.read_csv(SAMPLE)[FEATURES].head(20).to_dict(orient="records")
    r = client.post("/predict", json={"flows": flows})
    assert r.status_code == 200
    data = r.json()
    assert data["n_flows"] == 20
    assert all(p["label"] in CLASSES and 0 <= p["confidence"] <= 1 for p in data["predictions"])


def test_attacks_only_filter():
    with open(SAMPLE, "rb") as f:
        data = client.post("/predict/csv", files={"file": ("flows.csv", f, "text/csv")}).json()
    assert all(p["is_attack"] for p in data["predictions"])
    assert len(data["predictions"]) == data["n_attacks"]


def test_missing_features_rejected():
    r = client.post("/predict", json={"flows": [{"dst_port": 80.0}]})
    assert r.status_code == 422


def test_rejects_non_csv():
    r = client.post("/predict/csv", files={"file": ("x.bin", b"\x00\x01\xff", "application/octet-stream")})
    assert r.status_code in (400, 422)
