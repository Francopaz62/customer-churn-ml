import pandas as pd


def get_risk_level(probability: float) -> str:
    if probability < 0.30:
        return "LOW"
    elif probability < 0.60:
        return "MEDIUM"
    return "HIGH"


def predict_customer(model, customer_data: dict, model_version: str):
    df = pd.DataFrame([customer_data])

    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]

    classes = list(getattr(model, "classes_", []))
    positive_index = classes.index("Yes") if "Yes" in classes else 1
    probability = float(probabilities[positive_index])

    return {
        "prediction": "CHURN" if prediction == "Yes" else "NO_CHURN",
        "probability": probability,
        "risk_level": get_risk_level(probability),
        "model_version": model_version,
    }
