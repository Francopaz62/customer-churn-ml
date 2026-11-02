import os

import dagshub
import mlflow.sklearn
from fastapi import FastAPI, HTTPException

from app.schemas import CustomerInput, PredictionResponse
from src.inference.predict import predict_customer


MODEL_NAME = os.getenv("MODEL_NAME", "modelo_abandono_clientes")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"


dagshub.init(
    repo_owner="Francopaz62",
    repo_name="customer-churn-ml",
    mlflow=True,
)


app = FastAPI(
    title="Customer Churn API",
    description="API para predicción de abandono de clientes",
    version="1.0.0",
)


try:
    model = mlflow.sklearn.load_model(MODEL_URI)
    model_load_error = None
except Exception as e:
    model = None
    model_load_error = str(e)


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "error",
                "message": "El modelo no pudo ser cargado",
                "error": model_load_error,
            },
        )

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo no está disponible",
        )

    try:
        return predict_customer(
            model=model,
            customer_data=customer.model_dump(),
            model_version=MODEL_VERSION,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error durante la predicción: {str(e)}",
        )
