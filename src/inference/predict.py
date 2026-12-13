import pandas as pd


def get_risk_level(probability: float) -> str:
    if probability < 0.30:
        return "LOW"
    elif probability < 0.60:
        return "MEDIUM"
    return "HIGH"


def predict_customer(model, customer_data: dict, model_version: str):
    df = pd.DataFrame([customer_data])
    # Con TotalCharges nulo u omitido la columna queda como object y el
    # imputador no la trata como faltante: se fuerza float64 (NaN se imputa).
    if "TotalCharges" not in df.columns:
        df["TotalCharges"] = None
    df = df.astype({"TotalCharges": "float64"})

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
