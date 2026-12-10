
import json
from pathlib import Path

import joblib
import numpy as np
import mlflow
import yaml

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from tracking import configure_mlflow


def main():
    with open("params.yaml", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    configure_mlflow(params["mlflow"]["experiment_name"])

    run_id_path = Path("reports/run_id.txt")
    if not run_id_path.exists():
        raise FileNotFoundError(
            "Не найден reports/run_id.txt. Сначала выполните обучение."
        )

    run_id = run_id_path.read_text(encoding="utf-8").strip()

    X_test = np.load("data/features/X_test.npy")
    y_test = np.load("data/features/y_test.npy")
    model = joblib.load("models/model.joblib")

    predictions = model.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
    }

    output_path = Path("reports/metrics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(output_path))

    print("Evaluation completed!")
    print("Metrics logged to MLflow Run:", run_id)
    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    main()
