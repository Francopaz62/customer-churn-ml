import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocess import build_preprocessor
from src.inference.predict import get_risk_level, predict_customer


VALORES_CATEGORICOS = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


@pytest.fixture(scope="module")
def pipeline_sintetico():
    """Pipeline real (preprocesador + regresión logística) entrenado con datos
    sintéticos de semilla fija: no necesita red ni DagsHub."""
    rng = np.random.default_rng(42)
    filas = 300

    X = pd.DataFrame(
        {columna: rng.choice(valores, size=filas) for columna, valores in VALORES_CATEGORICOS.items()}
    )
    X["SeniorCitizen"] = rng.integers(0, 2, size=filas)
    X["tenure"] = rng.integers(0, 73, size=filas)
    X["MonthlyCharges"] = rng.uniform(18, 120, size=filas).round(2)
    X["TotalCharges"] = (X["tenure"] * X["MonthlyCharges"]).astype("float64")
    y = np.where(rng.random(filas) < 0.3, "Yes", "No")

    model = Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    model.fit(X, y)
    return model


class FakeModel:
    classes_ = ["No", "Yes"]

    def predict(self, df):
        return ["Yes"]

    def predict_proba(self, df):
        return [[0.10, 0.90]]


def test_risk_level_low():
    assert get_risk_level(0.10) == "LOW"


def test_risk_level_medium():
    assert get_risk_level(0.45) == "MEDIUM"


def test_risk_level_high():
    assert get_risk_level(0.90) == "HIGH"


def test_risk_level_limites():
    assert get_risk_level(0.29) == "LOW"
    assert get_risk_level(0.30) == "MEDIUM"
    assert get_risk_level(0.59) == "MEDIUM"
    assert get_risk_level(0.60) == "HIGH"


def test_predict_customer():
    model = FakeModel()

    customer = {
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

    result = predict_customer(
        model=model,
        customer_data=customer,
        model_version="1",
    )

    assert result["prediction"] == "CHURN"
    assert result["probability"] == 0.90
    assert result["risk_level"] == "HIGH"
    assert result["model_version"] == "1"


CLIENTE_NUEVO = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 0,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 45.50,
}


def _verificar_resultado(result):
    assert result["prediction"] in ["CHURN", "NO_CHURN"]
    assert 0 <= result["probability"] <= 1
    assert result["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert result["model_version"] == "1"


def test_predict_customer_total_charges_none(pipeline_sintetico):
    customer = {**CLIENTE_NUEVO, "TotalCharges": None}

    result = predict_customer(pipeline_sintetico, customer, model_version="1")

    _verificar_resultado(result)


def test_predict_customer_total_charges_omitido(pipeline_sintetico):
    customer = dict(CLIENTE_NUEVO)

    result = predict_customer(pipeline_sintetico, customer, model_version="1")

    _verificar_resultado(result)
