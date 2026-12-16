from pathlib import Path

import joblib
import pandas as pd

from src.featurize import transform_features

MODEL_FILE = Path("models/model.joblib")
PREPROCESSOR_FILE = Path("data/features/preprocessor.joblib")


def load_artifacts():
    """Загружает модель и преобразователь признаков."""
    if not MODEL_FILE.exists() or not PREPROCESSOR_FILE.exists():
        raise FileNotFoundError(
            "Модель или preprocessor не найдены. Сначала выполните dvc repro."
        )
    return joblib.load(MODEL_FILE), joblib.load(PREPROCESSOR_FILE)


def prepare_features(frame: pd.DataFrame, preprocessor):
    """Удаляет целевую колонку, если она присутствует, и строит признаки."""
    features = frame.drop(columns=["G3"], errors="ignore")
    return transform_features(preprocessor, features)


def predict_frame(
    frame: pd.DataFrame,
    model=None,
    preprocessor=None,
):
    """Возвращает предсказания для переданных исходных наблюдений."""
    if model is None or preprocessor is None:
        model, preprocessor = load_artifacts()

    X_new = prepare_features(frame, preprocessor)
    return model.predict(X_new)
