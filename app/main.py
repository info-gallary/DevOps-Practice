import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import IrisFeatures, PredictionResponse

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/iris_xgb_model.joblib"))

ml_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. Run ml/train.py to train and save a model first."
        )
    bundle = joblib.load(MODEL_PATH)
    ml_state["model"] = bundle["model"]
    ml_state["target_names"] = bundle["target_names"]
    yield
    ml_state.clear()


app = FastAPI(title="Iris XGBoost API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": "model" in ml_state}


@app.post("/predict", response_model=PredictionResponse)
async def predict(features: IrisFeatures):
    model = ml_state.get("model")
    target_names = ml_state.get("target_names")
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    row = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]

    pred = int(model.predict(row)[0])
    proba = model.predict_proba(row)[0]

    label = target_names[pred]
    probabilities = {name: float(p) for name, p in zip(target_names, proba)}

    return PredictionResponse(prediction=pred, label=label, probabilities=probabilities)
