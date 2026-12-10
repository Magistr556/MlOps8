
from pathlib import Path

import joblib
import numpy as np
import yaml
import mlflow

from sklearn.ensemble import RandomForestRegressor

from tracking import tracking_run, log_trained_model


def main():
    with open("params.yaml", encoding="utf-8") as file:
        all_params = yaml.safe_load(file)

    params = all_params["train"]
    mlflow_params = all_params["mlflow"]

    X_train = np.load("data/features/X_train.npy")
    y_train = np.load("data/features/y_train.npy")

    model = RandomForestRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        random_state=params["random_state"],
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    output_dir = Path("models")
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")

    run_params = {
        "model_type": "RandomForestRegressor",
        "dataset": "Student Performance",
        **params,
    }

    with tracking_run(
        run_params,
        mlflow_params["experiment_name"],
    ) as run:
        log_trained_model(model, X_train)

        reports_dir = Path("reports")
        reports_dir.mkdir(parents=True, exist_ok=True)

        with open(reports_dir / "run_id.txt", "w", encoding="utf-8") as file:
            file.write(run.info.run_id)

    print("Model training completed!")
    print("Training samples:", len(y_train))
    print("Number of features:", X_train.shape[1])


if __name__ == "__main__":
    main()
