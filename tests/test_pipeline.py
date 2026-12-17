from fastapi.testclient import TestClient
from src.train import train_and_evaluate
from src.api import app

client = TestClient(app)

def test_model_meets_clinical_recall_gate():
    metrics = train_and_evaluate(target_recall=0.88)
    assert metrics["recall_sensitivity"] >= 0.85, "Model failed minimum clinical sensitivity!"
    assert metrics["pr_auc"] >= 0.70, "PR-AUC below acceptable baseline!"

def test_api_handles_missing_lactate_lab():
    # High heart rate + low BP (Shock Index = 1.38) with NO lactate lab resulted yet
    response = client.post(
        "/predict-risk",
        json={
            "patient_id": "ICU-12",
            "heart_rate": 122.0,
            "systolic_bp": 88.0,
            "resp_rate": 27.0,
            "temp_c": 38.9,
            "wbc_count": None,
            "lactate": None
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["alert_level"] == "CRITICAL_SEPSIS_ALERT"
    assert data["shock_index"] > 1.3
