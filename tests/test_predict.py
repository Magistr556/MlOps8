import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from src.featurize import make_preprocessor
from src.predict import predict_frame, prepare_features


def sample_frame():
    return pd.DataFrame(
        {
            "age": [16, 17, 18, 16],
            "studytime": [2, 3, 1, 4],
            "sex": ["F", "M", "F", "M"],
        }
    )


def fitted_objects():
    frame = sample_frame()
    preprocessor = make_preprocessor(frame)
    preprocessor.fit(frame)
    model = DummyRegressor(strategy="mean")
    model.fit(preprocessor.transform(frame), [10, 11, 12, 13])
    return model, preprocessor


def test_prepared_features_have_expected_row_count():
    _, preprocessor = fitted_objects()
    result = prepare_features(sample_frame(), preprocessor)
    assert result.shape[0] == 4


def test_prediction_returns_one_value_per_record():
    model, preprocessor = fitted_objects()
    predictions = predict_frame(sample_frame(), model, preprocessor)
    assert len(predictions) == len(sample_frame())


def test_predictions_are_finite():
    model, preprocessor = fitted_objects()
    predictions = predict_frame(sample_frame(), model, preprocessor)
    assert np.isfinite(predictions).all()
