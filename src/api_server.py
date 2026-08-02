"""Phase 9: FastAPI serving layer for the recommended model (logistic regression).

The pipeline is fit once at startup on the full 734-row training set with the fixed
hyperparameters selected in Phase 5 (same approach as interpret.py/mlflow_tracking.py:
evaluate.select_final_hyperparameters), not loaded from a pickled artifact -- this
keeps the API self-contained and reproducible from a fresh clone without depending on
a specific MLflow run_id.

Training data comes from data_ingestion.get_train_test_data() (in-memory download +
clean + split), not train.load_train_data() (which reads a saved train.csv) -- this
service must start correctly even if the CLI pipeline has never been run, e.g. on a
fresh clone where only `pip install` has happened so far.
"""

from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src import config, data_ingestion, evaluate, train

MODEL_STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    train_df, _ = data_ingestion.get_train_test_data(save=False)
    X, y = train_df[config.FEATURE_COLUMNS], train_df[config.BINARY_TARGET_COLUMN]
    MODEL_STATE["pipeline"] = evaluate.select_final_hyperparameters(
        train.build_logreg_pipeline(), train.LOGREG_PARAM_GRID, X, y,
    )
    yield
    MODEL_STATE.clear()


app = FastAPI(
    title="MedPredict API",
    description="Heart disease risk prediction (logistic regression, trained on the "
                 "UCI combined 4-site dataset). Research/portfolio use only -- not a "
                 "medical device, not validated for clinical decision-making.",
    version=config.MODEL_VERSION,
    lifespan=lifespan,
)


class PatientFeatures(BaseModel):
    age: int = Field(..., ge=config.FEATURE_BOUNDS["age"][0], le=config.FEATURE_BOUNDS["age"][1],
                      description="Age in years")
    sex: Literal[0, 1] = Field(..., description="1 = male, 0 = female")
    cp: Literal[1, 2, 3, 4] = Field(
        ..., description="Chest pain type: 1=typical angina, 2=atypical angina, "
                          "3=non-anginal pain, 4=asymptomatic")
    trestbps: float = Field(..., ge=config.FEATURE_BOUNDS["trestbps"][0], le=config.FEATURE_BOUNDS["trestbps"][1],
                             description="Resting blood pressure, mm Hg on admission")
    chol: float = Field(..., ge=config.FEATURE_BOUNDS["chol"][0], le=config.FEATURE_BOUNDS["chol"][1],
                         description="Serum cholesterol, mg/dl")
    fbs: Literal[0, 1] = Field(..., description="Fasting blood sugar > 120 mg/dl: 1=true, 0=false")
    restecg: Literal[0, 1, 2] = Field(
        ..., description="Resting ECG: 0=normal, 1=ST-T wave abnormality, "
                          "2=probable/definite left ventricular hypertrophy")
    thalach: float = Field(..., ge=config.FEATURE_BOUNDS["thalach"][0], le=config.FEATURE_BOUNDS["thalach"][1],
                            description="Maximum heart rate achieved")
    exang: Literal[0, 1] = Field(..., description="Exercise-induced angina: 1=yes, 0=no")
    oldpeak: float = Field(..., ge=config.FEATURE_BOUNDS["oldpeak"][0], le=config.FEATURE_BOUNDS["oldpeak"][1],
                            description="ST depression induced by exercise relative to rest")
    slope: Literal[1, 2, 3] = Field(
        ..., description="Slope of peak exercise ST segment: 1=upsloping, 2=flat, 3=downsloping")

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 57, "sex": 1, "cp": 4, "trestbps": 140, "chol": 241,
                "fbs": 0, "restecg": 0, "thalach": 123, "exang": 1,
                "oldpeak": 0.2, "slope": 2,
            }
        }
    }


class PredictionResponse(BaseModel):
    probability: float = Field(..., description="Predicted probability of heart disease presence")
    model_version: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": config.MODEL_VERSION}


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientFeatures) -> PredictionResponse:
    row = pd.DataFrame([patient.model_dump()])[config.FEATURE_COLUMNS]
    probability = float(MODEL_STATE["pipeline"].predict_proba(row)[0, 1])
    return PredictionResponse(probability=probability, model_version=config.MODEL_VERSION)
