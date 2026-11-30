"""Leak-free re-evaluation of the paper's per-day experiments.

For each attack day (Tue-Fri) and each task (binary, multi-class), every model is evaluated
with stratified 5-fold cross-validation on the de-duplicated data. Outputs go to results/.

Usage:  python evaluate.py [--days Thursday Friday] [--models RF Voting] [--tasks multiclass]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).parent / "src"))
from nids.data import ATTACK_DAYS, load_day, split_xy  # noqa: E402
from nids.models import MODELS  # noqa: E402

RESULTS = Path("results")


def cross_validate(make_model, X, y_enc, n_splits=5):
    """Out-of-fold predictions and probabilities for every row."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    n_classes = len(np.unique(y_enc))
    pred = np.zeros(len(y_enc), dtype=int)
    proba = np.zeros((len(y_enc), n_classes))
    for train, test in skf.split(X, y_enc):
        model = make_model()
        model.fit(X.iloc[train], y_enc[train])
        proba[test] = model.predict_proba(X.iloc[test])
        pred[test] = proba[test].argmax(1)
    return pred, proba


def score(task, y, pred, proba, classes):
    if task == "binary":
        return {"precision": precision_score(y, pred), "recall": recall_score(y, pred),
                "f1": f1_score(y, pred), "accuracy": accuracy_score(y, pred),
                "roc_auc": roc_auc_score(y, proba[:, 1])}
    report = classification_report(y, pred, target_names=classes, output_dict=True, zero_division=0)
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "weighted_f1": f1_score(y, pred, average="weighted"),
            "per_class": {c: {k: report[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in classes},
            "confusion_matrix": confusion_matrix(y, pred).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", default=ATTACK_DAYS)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--tasks", nargs="+", default=["binary", "multiclass"])
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "cv_results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for day in args.days:
        df = load_day(day)
        for task in args.tasks:
            X, y = split_xy(df, task)
            le = LabelEncoder().fit(y)
            y_enc = le.transform(y)
            classes = [str(c) for c in le.classes_]
            for name in args.models:
                t0 = time.time()
                pred, proba = cross_validate(MODELS[name], X, y_enc)
                res = score(task, y_enc, pred, proba, classes)
                res["seconds"] = round(time.time() - t0, 1)
                res["n_flows"] = len(df)
                results.setdefault(task, {}).setdefault(day, {})[name] = res
                headline = res["f1"] if task == "binary" else res["macro_f1"]
                print(f"[{task:10s}] {day:9s} {name:9s} {'F1' if task == 'binary' else 'macro-F1'}={headline:.4f}  acc={res['accuracy']:.4f}  ({res['seconds']}s)", flush=True)
                out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
