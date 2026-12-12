import pytest
from fastapi.testclient import TestClient

import app.main as api


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "cargar_modelo", lambda: object())
    monkeypatch.setattr(
        api,
        "predict_customer",
        lambda model, customer_data, model_version: {
            "prediction": "NO_CHURN",
            "probability": 0.2,
            "risk_level": "LOW",
            "model_version": model_version,
        },
    )

    with TestClient(api.app) as client:
        yield client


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


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": "modelo_abandono_clientes",
        "model_version": "1",
    }


def test_predict_valido(client):
    response = client.post("/predict", json=cliente_valido)

    assert response.status_code == 200
    assert response.json() == {
        "prediction": "NO_CHURN",
        "probability": 0.2,
        "risk_level": "LOW",
        "model_version": "1",
    }



def test_predict_entrada_invalida(client):
    cliente_invalido = cliente_valido.copy()
    cliente_invalido["gender"] = "INVALIDO"

    response = client.post("/predict", json=cliente_invalido)

    assert response.status_code == 422



def test_modelo_no_disponible(monkeypatch):
    def fallar_carga():
        raise RuntimeError("Detalle interno de prueba")

    monkeypatch.setattr(api, "cargar_modelo", fallar_carga)

    with TestClient(api.app) as client:
        salud = client.get("/health")
        prediccion = client.post("/predict", json=cliente_valido)

    assert salud.status_code == 503
    assert salud.json() == {"detail": "El modelo no está disponible"}
    assert prediccion.status_code == 503
    assert prediccion.json() == {"detail": "El modelo no está disponible"}


def test_error_de_prediccion(client, monkeypatch):
    def fallar_prediccion(**kwargs):
        raise RuntimeError("Detalle interno de prueba")

    monkeypatch.setattr(api, "predict_customer", fallar_prediccion)

    response = client.post("/predict", json=cliente_valido)

    assert response.status_code == 500
    assert response.json() == {"detail": "No se pudo completar la predicción"}