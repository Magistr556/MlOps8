from fastapi.testclient import TestClient

import src.api as api

client = TestClient(api.app)


def valid_record():
    return {
        "school": "GP",
        "sex": "F",
        "age": 16,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 4,
        "Fedu": 4,
        "Mjob": "at_home",
        "Fjob": "teacher",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 2,
        "studytime": 2,
        "failures": 0,
        "schoolsup": "yes",
        "famsup": "no",
        "paid": "no",
        "activities": "no",
        "nursery": "yes",
        "higher": "yes",
        "internet": "no",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 1,
        "health": 3,
        "absences": 4,
        "G1": 10,
        "G2": 11,
    }


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint_returns_predictions(monkeypatch):
    monkeypatch.setattr(
        api,
        "predict_frame",
        lambda frame: [12.5] * len(frame),
    )
    response = client.post(
        "/predict",
        json={"records": [valid_record(), valid_record()]},
    )
    assert response.status_code == 200
    assert response.json()["predictions"] == [12.5, 12.5]


def test_predict_rejects_invalid_age():
    record = valid_record()
    record["age"] = 42
    response = client.post("/predict", json={"records": [record]})
    assert response.status_code == 422
