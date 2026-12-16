from pathlib import Path

import joblib
import numpy as np
import pytest

ARTIFACTS = [
    Path("models/model.joblib"),
    Path("data/features/X_test.npy"),
    Path("reports/metrics.json"),
]

pytestmark = pytest.mark.skipif(
    not all(path.exists() for path in ARTIFACTS),
    reason="Артефакты DVC отсутствуют: сначала выполните dvc pull и dvc repro",
)


def test_model_exists():
    assert Path("models/model.joblib").exists()


def test_model_prediction():
    model = joblib.load("models/model.joblib")
    X_test = np.load("data/features/X_test.npy")
    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()


def test_metrics():
    import json

    with open("reports/metrics.json", encoding="utf-8") as file:
        metrics = json.load(file)

    assert {"MAE", "RMSE", "R2"} <= set(metrics)
    assert metrics["MAE"] >= 0
    assert metrics["RMSE"] >= 0
