from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pandera.errors import SchemaErrors
from pydantic import BaseModel, Field

from src.predict import predict_frame
from src.schema import validate_prediction

app = FastAPI(
    title="Student Performance Prediction",
    version="1.0",
)


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1)


class PredictResponse(BaseModel):
    predictions: list[float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    frame = pd.DataFrame(request.records)

    try:
        frame = validate_prediction(frame)
    except SchemaErrors as error:
        details = error.failure_cases.to_dict(orient="records")
        raise HTTPException(status_code=422, detail=details) from error

    try:
        values = predict_frame(frame)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return PredictResponse(predictions=[round(float(value), 2) for value in values])
