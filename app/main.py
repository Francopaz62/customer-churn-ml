import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter

import dagshub
import mlflow.sklearn
from fastapi import FastAPI, HTTPException, Request

from app.schemas import CustomerInput, PredictionResponse
from src.inference.predict import predict_customer


logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("MODEL_NAME", "modelo_abandono_clientes")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"


def cargar_modelo():
    dagshub.init(
        repo_owner="Francopaz62",
        repo_name="customer-churn-ml",
        mlflow=True,
    )
    return mlflow.sklearn.load_model(MODEL_URI)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        app.state.model = cargar_modelo()
    except Exception:
        logger.exception("No se pudo cargar el modelo al iniciar la API")

    yield


app = FastAPI(
    title="Customer Churn API",
    description="API para predicción de abandono de clientes",
    version="1.0.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def registrar_solicitud(request: Request, call_next):
    ruta = request.url.path
    if ruta not in {"/health", "/predict"}:
        return await call_next(request)

    inicio = perf_counter()
    codigo = 500

    try:
        respuesta = await call_next(request)
        codigo = respuesta.status_code
        return respuesta
    finally:
        duracion_ms = (perf_counter() - inicio) * 1000
        logging.getLogger("uvicorn.error").info(
            "solicitud metodo=%s ruta=%s estado=%s duracion_ms=%.1f",
            request.method,
            ruta,
            codigo,
            duracion_ms,
        )
@app.get("/health")

def health(request: Request):
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="El modelo no está disponible")

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput, request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="El modelo no está disponible")

    try:
        return predict_customer(
            model=model,
            customer_data=customer.model_dump(),
            model_version=MODEL_VERSION,
        )
    except Exception:
        logger.exception("Falló la predicción")
        raise HTTPException(
            status_code=500,
            detail="No se pudo completar la predicción",
        ) from None