from src.inference.predict import get_risk_level, predict_customer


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
