
import os
from contextlib import contextmanager

import cloudpickle
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature


def configure_mlflow(experiment_name):
    """Настройка подключения к MLflow."""
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(experiment_name)


@contextmanager
def tracking_run(params, experiment_name):
    """Создание запуска и логирование параметров."""
    configure_mlflow(experiment_name)

    with mlflow.start_run() as run:
        mlflow.log_params(params)
        print("MLflow Run ID:", run.info.run_id)
        yield run


def log_trained_model(model, X_train):
    """Сохранение модели и информации о её окружении."""
    input_example = X_train[:5]
    predictions = model.predict(input_example)
    signature = infer_signature(input_example, predictions)

    pip_requirements = [
        f"scikit-learn=={sklearn.__version__}",
        f"pandas=={pd.__version__}",
        f"numpy=={np.__version__}",
        f"cloudpickle=={cloudpickle.__version__}",
    ]

    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        signature=signature,
        input_example=input_example,
        pip_requirements=pip_requirements,
        serialization_format="cloudpickle",
    )

    print("Модель сохранена в MLflow")
