from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(X_train: pd.DataFrame, scale_numeric: bool = True):
    """Создаёт преобразователь по типам колонок обучающей выборки."""
    numeric_features = X_train.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()
    categorical_features = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )


def transform_features(preprocessor, frame: pd.DataFrame, fit: bool = False):
    """Обучает преобразователь или применяет уже обученный."""
    if fit:
        return preprocessor.fit_transform(frame)
    return preprocessor.transform(frame)


def main():
    with open("params.yaml", encoding="utf-8") as file:
        params = yaml.safe_load(file)["featurize"]

    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    X_train = train_df.drop(columns=["G3"])
    y_train = train_df["G3"]
    X_test = test_df.drop(columns=["G3"])
    y_test = test_df["G3"]

    preprocessor = make_preprocessor(X_train, params["scale_numeric"])
    X_train_processed = transform_features(preprocessor, X_train, fit=True)
    X_test_processed = transform_features(preprocessor, X_test)

    output_dir = Path("data/features")
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "X_train.npy", X_train_processed)
    np.save(output_dir / "X_test.npy", X_test_processed)
    np.save(output_dir / "y_train.npy", y_train.to_numpy())
    np.save(output_dir / "y_test.npy", y_test.to_numpy())
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")

    print("Processed training shape:", X_train_processed.shape)
    print("Processed testing shape:", X_test_processed.shape)


if __name__ == "__main__":
    main()
