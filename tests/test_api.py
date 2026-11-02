from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)

cliente_valido = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.90,
    "TotalCharges": 1078.80,
}


def test_health():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["model"] == "modelo_abandono_clientes"
    assert data["model_version"] == "1"


def test_predict_valido():
    response = client.post("/predict", json=cliente_valido)

    assert response.status_code == 200

    data = response.json()
    assert "prediction" in data
    assert "probability" in data
    assert "risk_level" in data
    assert "model_version" in data

    assert data["prediction"] in ["CHURN", "NO_CHURN"]
    assert 0 <= data["probability"] <= 1
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert data["model_version"] == "1"


def test_predict_entrada_invalida():
    cliente_invalido = cliente_valido.copy()
    cliente_invalido["gender"] = "INVALIDO"

    response = client.post("/predict", json=cliente_invalido)

    assert response.status_code == 422
