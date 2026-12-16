import numpy as np
import pandas as pd

from src.featurize import make_preprocessor, transform_features
from src.predict import prepare_features


def sample_features():
    return pd.DataFrame(
        {
            "age": [16, 17, 18, 16],
            "studytime": [2, 3, 1, 4],
            "sex": ["F", "M", "F", "M"],
        }
    )


def test_target_column_is_not_used_as_feature():
    frame = sample_features()
    frame["G3"] = [10, 12, 8, 15]
    preprocessor = make_preprocessor(frame.drop(columns=["G3"]))
    preprocessor.fit(frame.drop(columns=["G3"]))

    result = prepare_features(frame, preprocessor)
    assert result.shape[0] == len(frame)


def test_transform_preserves_number_of_rows():
    frame = sample_features()
    preprocessor = make_preprocessor(frame)
    result = transform_features(preprocessor, frame, fit=True)

    assert result.shape[0] == len(frame)


def test_unknown_category_does_not_break_transform():
    train = sample_features()
    preprocessor = make_preprocessor(train)
    preprocessor.fit(train)

    new_data = pd.DataFrame({"age": [17], "studytime": [2], "sex": ["X"]})
    result = transform_features(preprocessor, new_data)

    assert result.shape[0] == 1
    assert np.isfinite(result).all()
