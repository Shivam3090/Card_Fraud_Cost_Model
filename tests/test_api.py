from fastapi.testclient import TestClient
from src.fraud.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_risky_transaction_is_not_approved():
    tx = {
        "amount": 640,
        "card_not_present": 1,
        "new_device": 1,
        "distance_km": 420,
        "velocity_1h": 3,
        "overnight": 0,
        "merchant_risk": 0.75,
    }
    body = client.post("/score", json=tx).json()
    assert body["decision"] in ("decline", "sms_confirm")
    assert len(body["reasons"]) == 3


def test_bad_input_is_rejected():
    tx = {
        "amount": -5,
        "card_not_present": 1,
        "new_device": 1,
        "distance_km": 420,
        "velocity_1h": 3,
        "overnight": 0,
        "merchant_risk": 0.75,
    }
    response = client.post("/score", json=tx)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "amount"]
