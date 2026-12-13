import logging
import uuid

import pytest
from fastapi.testclient import TestClient

import app.main as api


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "cargar_modelo", lambda: object())
    monkeypatch.setattr(api, "obtener_run_id", lambda: "run-de-prueba")
    monkeypatch.setattr(api, "IMAGE_VERSION", "abc1234")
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


@pytest.fixture
def logs(caplog):
    # El logger de la API no propaga al root: se le agrega el handler de caplog.
    api.logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="churn_api")
    yield caplog
    api.logger.removeHandler(caplog.handler)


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
        "run_id": "run-de-prueba",
        "image_version": "abc1234",
    }


class FakeModelVersion:
    run_id = "run-desde-mlflow"


def test_obtener_run_id_desde_mlflow(monkeypatch):
    llamadas = []

    class FakeClient:
        def get_model_version(self, name, version):
            llamadas.append((name, version))
            return FakeModelVersion()

    monkeypatch.setattr(api, "MlflowClient", FakeClient)

    assert api.obtener_run_id() == "run-desde-mlflow"
    assert llamadas == [("modelo_abandono_clientes", "1")]


def test_health_sin_run_id_no_rompe_el_arranque(monkeypatch):
    class ClienteQueFalla:
        def get_model_version(self, name, version):
            raise RuntimeError("MLflow no disponible")

    monkeypatch.setattr(api, "cargar_modelo", lambda: object())
    monkeypatch.setattr(api, "MlflowClient", ClienteQueFalla)
    monkeypatch.setattr(api, "IMAGE_VERSION", None)

    with TestClient(api.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["run_id"] is None
    assert response.json()["image_version"] is None


def test_predict_valido(client):
    response = client.post("/predict", json=cliente_valido)

    assert response.status_code == 200
    cuerpo = response.json()
    assert cuerpo == {
        "prediction": "NO_CHURN",
        "probability": 0.2,
        "risk_level": "LOW",
        "model_version": "1",
        "request_id": cuerpo["request_id"],
    }
    assert uuid.UUID(cuerpo["request_id"])
    assert response.headers["X-Request-ID"] == cuerpo["request_id"]


def test_request_id_entrante_se_respeta(client):
    response = client.post(
        "/predict", json=cliente_valido, headers={"X-Request-ID": "pedido-123"}
    )

    assert response.headers["X-Request-ID"] == "pedido-123"
    assert response.json()["request_id"] == "pedido-123"


def test_request_id_entrante_invalido_se_reemplaza(client):
    response = client.get("/health", headers={"X-Request-ID": "a b;<script>"})

    request_id = response.headers["X-Request-ID"]
    assert request_id != "a b;<script>"
    assert uuid.UUID(request_id)


def test_request_id_en_todas_las_respuestas(client):
    salud = client.get("/health")
    invalida = client.post("/predict", json={"gender": "INVALIDO"})

    assert uuid.UUID(salud.headers["X-Request-ID"])
    assert invalida.status_code == 422
    assert uuid.UUID(invalida.headers["X-Request-ID"])


def test_logs_de_prediccion(client, logs):
    response = client.post("/predict", json=cliente_valido)
    request_id = response.headers["X-Request-ID"]

    prediccion = [r for r in logs.records if r.getMessage().startswith("prediccion")]
    assert len(prediccion) == 1
    assert prediccion[0].request_id == request_id
    assert "model_version=1" in prediccion[0].getMessage()
    assert "duracion_ms=" in prediccion[0].getMessage()
    assert all(r.request_id == request_id for r in logs.records)
    # No se registra el cuerpo de la solicitud.
    assert "Fiber optic" not in logs.text
    assert "Electronic check" not in logs.text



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


def test_error_de_prediccion(client, monkeypatch, logs):
    def fallar_prediccion(**kwargs):
        raise RuntimeError("Detalle interno de prueba")

    monkeypatch.setattr(api, "predict_customer", fallar_prediccion)

    response = client.post("/predict", json=cliente_valido)

    assert response.status_code == 500
    assert response.json() == {"detail": "No se pudo completar la predicción"}

    errores = [r for r in logs.records if r.levelno == logging.ERROR]
    assert len(errores) == 1
    assert errores[0].request_id == response.headers["X-Request-ID"]
