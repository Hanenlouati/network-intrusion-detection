"""Import the cross-validation results and the deployed model's scores into MLflow.

One MLflow run per (task, day, model), e.g. "multiclass / Thursday / XGBoost", with
precision, recall, F1, ROC-AUC and training time, plus one run for the deployment model
(XGBoost on all days, 20% hold-out). Compare them in the MLflow UI.

Usage:  pip install mlflow
        python scripts/log_runs_to_mlflow.py     then:  mlflow ui   (→ http://localhost:5000)
"""
import json
from pathlib import Path

import mlflow

ROOT = Path(__file__).parent.parent
cv = json.loads((ROOT / "results" / "cv_results.json").read_text())
holdout = json.loads((ROOT / "results" / "deploy_holdout.json").read_text())

mlflow.set_experiment("nids-cross-validation")
for task, days in cv.items():
    for day, models in days.items():
        for model, scores in models.items():
            with mlflow.start_run(run_name=f"{task} / {day} / {model}"):
                mlflow.log_params({"task": task, "day": day, "model": model, "cv_folds": 5, "n_flows": scores.get("n_flows")})
                mlflow.log_metrics({k: v for k, v in scores.items() if k != "n_flows" and isinstance(v, (int, float))})
print(f"logged {sum(len(m) for d in cv.values() for m in d.values())} cross-validation runs")

mlflow.set_experiment("nids-deployment")
with mlflow.start_run(run_name="xgboost-all-days"):
    mlflow.log_params({"model": "XGBoost", "data": "all days", "test_split": 0.2, "smote": "rare classes"})
    mlflow.log_metrics({k: holdout[k] for k in ("accuracy", "macro_f1", "weighted_f1")})
    mlflow.log_metrics({f"f1_{c.replace(' ', '_')}": v["f1-score"] for c, v in holdout["per_class"].items()
                        if isinstance(v, dict) and "f1-score" in v})
    mlflow.log_artifact(str(ROOT / "results" / "deploy_holdout.json"))
print("logged the deployment model")
