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


def test_dashboard_static_page():
    """verify dashboard static HTML page is served on root."""
    response = client.get("/")
    assert response.status_code == 200
    assert "AntiFraud Ops" in response.text


def test_api_metrics_models_endpoint():
    """verify model metrics endpoint returns structured dictionary."""
    response = client.get("/api/metrics/models")
    assert response.status_code == 200
    data = response.json()
    assert "synthetic" in data


def test_api_metrics_cycles_endpoint():
    """verify cycles endpoint returns structured dictionary."""
    response = client.get("/api/metrics/cycles")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data or "total_detected_cycles" in data or "total_cycles_detected" in data


def test_api_gcp_status_endpoint():
    """verify gcp status endpoint returns structured dictionary."""
    response = client.get("/api/gcp/status")
    assert response.status_code == 200
    data = response.json()
    assert "clusters" in data
    assert "storage" in data


def test_predict_legitimate_transaction():
    """verify prediction on clean low-risk transaction with conformal interval."""
    with TestClient(app) as test_client:
        payload = {
            "amount_paid": 50.0,
            "currency": "US Dollar",
            "sender_tx_count_1h": 1,
            "sender_tx_count_24h": 2,
            "sender_amount_sum_24h": 100.0,
            "receiver_amount_sum_24h": 80.0,
            "in_out_ratio_24h": 0.8,
            "is_in_cycle": 0,
            "fan_in_count": 1,
            "fan_out_count": 1,
            "degree_in": 1,
            "degree_out": 1,
            "scatter_gather_flag": 0,
        }

        response = test_client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "fraud_score" in data
        assert "calibrated_risk_score" in data
        assert "conformal_interval" in data
        assert len(data["conformal_interval"]) == 2
        assert "coverage_guarantee" in data
        assert data["coverage_guarantee"] == 0.90
        assert "conformal_status" in data
        assert "is_flagged" in data
        assert "shap_explanations" in data
        assert "narrative_explanation" in data
        assert "decision_threshold" in data
        assert data["narrative_source"] == "rule_based"
        assert data["status"] in ["APPROVED", "ALERT"]


def test_predict_suspicious_transaction_with_llm_narrative():
    """verify prediction payload parsing with constrained LLM narrative generation."""
    with TestClient(app) as test_client:
        payload = {
            "amount_paid": 20000.0,
            "currency": "US Dollar",
            "sender_tx_count_1h": 15,
            "sender_tx_count_24h": 45,
            "sender_amount_sum_24h": 150000.0,
            "receiver_amount_sum_24h": 145000.0,
            "in_out_ratio_24h": 0.97,
            "is_in_cycle": 1,
            "fan_in_count": 5,
            "fan_out_count": 8,
            "degree_in": 12,
            "degree_out": 18,
            "scatter_gather_flag": 1,
            "use_llm_narrative": True,
        }

        response = test_client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert "fraud_score" in data
        assert "calibrated_risk_score" in data
        assert "conformal_interval" in data
        assert "conformal_status" in data
        assert data["narrative_source"] in ["llm_structured", "rule_based_fallback"]
        assert len(data["narrative_explanation"]) > 20
