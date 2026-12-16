import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.schema import validate_raw


def valid_frame():
    return pd.DataFrame(
        {
            "school": ["GP"],
            "sex": ["F"],
            "age": [16],
            "address": ["U"],
            "famsize": ["GT3"],
            "Pstatus": ["T"],
            "Medu": [4],
            "Fedu": [4],
            "Mjob": ["at_home"],
            "Fjob": ["teacher"],
            "reason": ["course"],
            "guardian": ["mother"],
            "traveltime": [2],
            "studytime": [2],
            "failures": [0],
            "schoolsup": ["yes"],
            "famsup": ["no"],
            "paid": ["no"],
            "activities": ["no"],
            "nursery": ["yes"],
            "higher": ["yes"],
            "internet": ["no"],
            "romantic": ["no"],
            "famrel": [4],
            "freetime": [3],
            "goout": [3],
            "Dalc": [1],
            "Walc": [1],
            "health": [3],
            "absences": [4],
            "G1": [10],
            "G2": [11],
            "G3": [12],
        }
    )


def test_valid_frame_passes_schema():
    assert len(validate_raw(valid_frame())) == 1


def test_invalid_age_is_rejected():
    frame = valid_frame()
    frame.loc[0, "age"] = 42
    with pytest.raises(SchemaErrors):
        validate_raw(frame)


def test_negative_target_is_rejected():
    frame = valid_frame()
    frame.loc[0, "G3"] = -5
    with pytest.raises(SchemaErrors):
        validate_raw(frame)
