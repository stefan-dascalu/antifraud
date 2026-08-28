import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict
import pandas as pd
import numpy as np
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# global model and explainer handles
MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "models" / "lightgbm_model.pkl"
model = None
explainer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """lifespan context manager to load trained model and explainer on startup."""
    global model, explainer
    if not MODEL_PATH.exists():
        raise RuntimeError(f"trained model file not found at: {MODEL_PATH}")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    explainer = shap.TreeExplainer(model)
    print("successfully loaded trained lightgbm model and initialized shap explainer.")
    yield


# initialize fastapi app with lifespan
app = FastAPI(
    title="AML Fraud Detection API",
    description="Containerized API for real-time transaction scoring and SHAP explainability.",
    version="1.0.0",
    lifespan=lifespan,
)


class TransactionPayload(BaseModel):
    """schema representing input transaction features."""

    amount_paid: float = Field(..., json_schema_extra={"example": 1500.0}, description="transaction amount paid")
    sender_tx_count_1h: int = Field(..., json_schema_extra={"example": 5}, description="sender tx count in last 1h")
    sender_tx_count_24h: int = Field(..., json_schema_extra={"example": 18}, description="sender tx count in last 24h")
    sender_amount_sum_24h: float = Field(..., json_schema_extra={"example": 12000.0}, description="sender total amount sent in 24h")
    receiver_amount_sum_24h: float = Field(..., json_schema_extra={"example": 11800.0}, description="receiver total amount received in 24h")
    in_out_ratio_24h: float = Field(..., json_schema_extra={"example": 0.98}, description="ratio of total received to sent")


class PredictionResponse(BaseModel):
    """schema representing scoring output and SHAP explanations."""

    fraud_score: float
    is_flagged: bool
    status: str
    shap_explanations: Dict[str, float]


@app.get("/health")
def health_check() -> Dict[str, str]:
    """health check endpoint for container probes."""
    return {"status": "ok", "service": "aml-fraud-detection-api"}


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(payload: TransactionPayload) -> PredictionResponse:
    """score a transaction for laundering risk and generate shap feature contributions."""
    if model is None or explainer is None:
        raise HTTPException(status_code=500, detail="model is not loaded.")

    feature_cols = [
        "amount_paid",
        "sender_tx_count_1h",
        "sender_tx_count_24h",
        "sender_amount_sum_24h",
        "receiver_amount_sum_24h",
        "in_out_ratio_24h",
    ]

    input_df = pd.DataFrame([[
        payload.amount_paid,
        payload.sender_tx_count_1h,
        payload.sender_tx_count_24h,
        payload.sender_amount_sum_24h,
        payload.receiver_amount_sum_24h,
        payload.in_out_ratio_24h,
    ]], columns=feature_cols)

    # predict risk probability
    fraud_score = float(model.predict_proba(input_df)[0, 1])

    # calculate shap values for explanation
    shap_vals = explainer.shap_values(input_df)
    if isinstance(shap_vals, list):
        shap_array = shap_vals[1][0]
    else:
        shap_array = shap_vals[0]

    shap_dict = {
        col: round(float(val), 4) for col, val in zip(feature_cols, shap_array)
    }

    # decision threshold
    is_flagged = fraud_score >= 0.5
    status = "ALERT" if is_flagged else "APPROVED"

    return PredictionResponse(
        fraud_score=round(fraud_score, 4),
        is_flagged=is_flagged,
        status=status,
        shap_explanations=shap_dict,
    )
