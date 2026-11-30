"""Train the deployment model: one XGBoost classifier on all five days (benign + 14 attack types).

Steps: load and de-duplicate every day -> stratified 80/20 hold-out split -> train XGBoost with
rare-class SMOTE -> report hold-out metrics -> export to ONNX for the in-browser demo.

Outputs:  models/nids_xgboost.onnx, models/metadata.json, results/deploy_holdout.json
Usage:    python train_deploy.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).parent / "src"))
from nids.data import DAYS, LABEL, load_day  # noqa: E402
from nids.models import RareClassSMOTE, xgboost  # noqa: E402

MODELS, RESULTS = Path("models"), Path("results")


def main():
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    df = pd.concat([load_day(d) for d in DAYS], ignore_index=True).drop_duplicates(ignore_index=True)
    X, y = df.drop(columns=[LABEL]), df[LABEL]
    features = list(X.columns)
    le = LabelEncoder().fit(y)
    y_enc = le.transform(y)
    print(f"{len(df):,} unique flows, {len(features)} features, {len(le.classes_)} classes")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=0.2, stratify=y_enc, random_state=42)
    X_tr, y_tr = RareClassSMOTE(min_count=2000).fit_resample(X_tr.to_numpy(np.float32), y_tr)

    t0 = time.time()
    model = xgboost().fit(X_tr, y_tr)
    print(f"trained in {time.time() - t0:.0f}s")

    pred = model.predict(X_te.to_numpy(np.float32))
    classes = [str(c) for c in le.classes_]
    report = classification_report(y_te, pred, target_names=classes, output_dict=True, zero_division=0)
    holdout = {"accuracy": accuracy_score(y_te, pred), "macro_f1": f1_score(y_te, pred, average="macro"),
               "weighted_f1": f1_score(y_te, pred, average="weighted"), "n_test": int(len(y_te)),
               "per_class": {c: {k: report[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in classes}}
    (RESULTS / "deploy_holdout.json").write_text(json.dumps(holdout, indent=1))
    print(classification_report(y_te, pred, target_names=classes, digits=3, zero_division=0))

    # Export to ONNX (probabilities as a plain tensor, which onnxruntime-web reads easily)
    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType
    onx = convert_xgboost(model, initial_types=[("flows", FloatTensorType([None, len(features)]))],
                          target_opset=15)
    (MODELS / "nids_xgboost.onnx").write_bytes(onx.SerializeToString())

    # Check ONNX == XGBoost on the test set
    import onnxruntime as ort
    sess = ort.InferenceSession(str(MODELS / "nids_xgboost.onnx"))
    onnx_proba = sess.run(None, {"flows": X_te.to_numpy(np.float32)[:5000]})[1]
    lgb_proba = model.predict_proba(X_te.to_numpy(np.float32)[:5000])
    agree = (onnx_proba.argmax(1) == lgb_proba.argmax(1)).mean()
    print(f"ONNX vs XGBoost: max prob diff {np.abs(onnx_proba - lgb_proba).max():.2e}, same class {agree:.4%}")

    (MODELS / "metadata.json").write_text(json.dumps(
        {"features": features, "classes": classes, "holdout_accuracy": holdout["accuracy"],
         "holdout_macro_f1": holdout["macro_f1"], "model": "XGBoost", "trained_on": DAYS, "n_flows": len(df)}, indent=1))
    print("saved models/nids_xgboost.onnx and models/metadata.json")


if __name__ == "__main__":
    main()
