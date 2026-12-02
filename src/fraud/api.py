from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.fraud.features import make_features, Features
from src.fraud.evaluate import reason_codes

bundle = joblib.load(Path("models/fraud_model.joblib"))
model, threshold = bundle["model"], bundle["threshold"]

app = FastAPI(title="Card Fraud Scoring API")


class Transaction(BaseModel):
    amount: float = Field(gt=0, description="Transaction amount in dollars")
    card_not_present: int = Field(ge=0, le=1)
    new_device: int = Field(ge=0, le=1)
    overnight: int = Field(ge=0, le=1)
    distance_km: float = Field(ge=0)
    velocity_1h: int = Field(ge=0)
    merchant_risk: float = Field(ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(tx: Transaction):
    """Return fraud probability, expected loss, and reason codes."""

    df = make_features(pd.DataFrame([tx.model_dump()]))
    prob = float(model.predict_proba(df[Features])[0, 1])
    expected_loss = prob * tx.amount

    decision = (
        "flagged" if expected_loss >= threshold and (prob > 0.8) else "not flagged"
    )
    sms_confirmation = "yes" if expected_loss >= threshold else "no"
    approve = "yes" if expected_loss < threshold else "no"

    reasons = reason_codes(model, df[Features]).iloc[0]

    return {
        "probability": round(prob, 4),
        "expected_loss": round(expected_loss, 2),
        "decision": decision,
        "sms_confirmation": sms_confirmation,
        "approve": approve,
        "reasons": [r for r in reasons.split(", ") if r],
    }
