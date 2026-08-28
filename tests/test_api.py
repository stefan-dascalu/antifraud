import sys
from pathlib import Path
from fastapi.testclient import TestClient

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.api import app

client = TestClient(app)


def test_health_endpoint():
    """verify health check endpoint returns 200 ok."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_legitimate_transaction():
    """verify prediction on clean low-risk transaction with narrative explanation."""
    with TestClient(app) as test_client:
        payload = {
            "amount_paid": 50.0,
            "sender_tx_count_1h": 1,
            "sender_tx_count_24h": 2,
            "sender_amount_sum_24h": 100.0,
            "receiver_amount_sum_24h": 80.0,
            "in_out_ratio_24h": 0.8,
        }

        response = test_client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "fraud_score" in data
        assert "is_flagged" in data
        assert "shap_explanations" in data
        assert "narrative_explanation" in data
        assert isinstance(data["narrative_explanation"], str)
        assert len(data["narrative_explanation"]) > 10
        assert data["status"] in ["APPROVED", "ALERT"]


def test_predict_suspicious_transaction():
    """verify prediction payload parsing, response structure, and natural language explanation."""
    with TestClient(app) as test_client:
        payload = {
            "amount_paid": 20000.0,
            "sender_tx_count_1h": 15,
            "sender_tx_count_24h": 45,
            "sender_amount_sum_24h": 150000.0,
            "receiver_amount_sum_24h": 145000.0,
            "in_out_ratio_24h": 0.97,
        }

        response = test_client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert data["fraud_score"] >= 0.0
        assert isinstance(data["shap_explanations"], dict)
        assert "narrative_explanation" in data
        assert "Primary risk driver" in data["narrative_explanation"] or "APPROVED" in data["narrative_explanation"]
