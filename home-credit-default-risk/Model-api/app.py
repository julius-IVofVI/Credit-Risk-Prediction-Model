import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "best_logistic_pipeline.joblib"
model = joblib.load(MODEL_PATH)
app = FastAPI(title="Credit Risk Model API")


class PredictionRequest(BaseModel):
    instances: list[dict[str, Any]]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    if not request.instances:
        raise HTTPException(status_code=422, detail="Provide at least one instance.")

    X = pd.DataFrame(request.instances)

    # If the pipeline was fitted with a DataFrame, preserve its training columns.
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None:
        missing = [col for col in feature_names if col not in X.columns]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required features: {missing}",
            )
        X = X[list(feature_names)]

    probabilities = model.predict_proba(X)
    predictions = model.predict(X)

    # Find class 1's probability rather than assuming it is always column 1.
    classes = list(model.classes_)
    positive_index = classes.index(1) if 1 in classes else None

    results = []
    for i, prediction in enumerate(predictions):
        result = {"prediction": prediction.item() if hasattr(prediction, "item") else prediction}
        if positive_index is not None:
            result["probability_class_1"] = float(probabilities[i, positive_index])
        results.append(result)

    return {"predictions": results}