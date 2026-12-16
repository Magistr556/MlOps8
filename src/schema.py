"""Схемы валидации исходных данных Student Performance."""

from __future__ import annotations

from pandera.pandas import Check, Column, DataFrameSchema


def _columns() -> dict:
    """Создаёт описание колонок исходного датасета."""
    return {
        "school": Column(str, Check.isin(["GP", "MS"]), nullable=False),
        "sex": Column(str, Check.isin(["F", "M"]), nullable=False),
        "age": Column(int, Check.in_range(15, 22), nullable=False),
        "address": Column(str, Check.isin(["U", "R"]), nullable=False),
        "famsize": Column(str, Check.isin(["LE3", "GT3"]), nullable=False),
        "Pstatus": Column(str, Check.isin(["T", "A"]), nullable=False),
        "Medu": Column(int, Check.in_range(0, 4), nullable=False),
        "Fedu": Column(int, Check.in_range(0, 4), nullable=False),
        "Mjob": Column(
            str,
            Check.isin(["teacher", "health", "services", "at_home", "other"]),
            nullable=False,
        ),
        "Fjob": Column(
            str,
            Check.isin(["teacher", "health", "services", "at_home", "other"]),
            nullable=False,
        ),
        "reason": Column(
            str, Check.isin(["home", "reputation", "course", "other"]), nullable=False
        ),
        "guardian": Column(
            str, Check.isin(["mother", "father", "other"]), nullable=False
        ),
        "traveltime": Column(int, Check.in_range(1, 4), nullable=False),
        "studytime": Column(int, Check.in_range(1, 4), nullable=False),
        "failures": Column(int, Check.in_range(0, 4), nullable=False),
        "schoolsup": Column(str, Check.isin(["yes", "no"]), nullable=False),
        "famsup": Column(str, Check.isin(["yes", "no"]), nullable=False),
        "paid": Column(str, Check.isin(["yes", "no"]), nullable=False),
        "activities": Column(str, Check.isin(["yes", "no"]), nullable=False),
        "nursery": Column(str, Check.isin(["yes", "no"]), nullable=False),
        "higher": Column(str, Check.isin(["yes", "no"]), nullable=False),
        "internet": Column(str, Check.isin(["yes", "no"]), nullable=False),
        "romantic": Column(str, Check.isin(["yes", "no"]), nullable=False),
        "famrel": Column(int, Check.in_range(1, 5), nullable=False),
        "freetime": Column(int, Check.in_range(1, 5), nullable=False),
        "goout": Column(int, Check.in_range(1, 5), nullable=False),
        "Dalc": Column(int, Check.in_range(1, 5), nullable=False),
        "Walc": Column(int, Check.in_range(1, 5), nullable=False),
        "health": Column(int, Check.in_range(1, 5), nullable=False),
        "absences": Column(int, Check.greater_than_or_equal_to(0), nullable=False),
        "G1": Column(int, Check.in_range(0, 20), nullable=False),
        "G2": Column(int, Check.in_range(0, 20), nullable=False),
        "G3": Column(int, Check.in_range(0, 20), nullable=False),
    }


RAW_SCHEMA = DataFrameSchema(
    _columns(),
    strict=False,
    coerce=True,
    name="student_performance_raw",
)

PREDICTION_SCHEMA = DataFrameSchema(
    {name: column for name, column in _columns().items() if name != "G3"},
    strict=False,
    coerce=True,
    name="student_performance_prediction",
)


def validate_raw(frame):
    """Проверяет исходный датасет до его разделения и обработки."""
    return RAW_SCHEMA.validate(frame, lazy=True)


def validate_prediction(frame):
    """Проверяет входные признаки для получения предсказаний."""
    return PREDICTION_SCHEMA.validate(frame, lazy=True)
