import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from time import perf_counter

import dagshub
import mlflow.sklearn
from fastapi import FastAPI, HTTPException, Request
from mlflow import MlflowClient

from app.schemas import CustomerInput, PredictionResponse
from src.inference.predict import predict_customer


MODEL_NAME = os.getenv("MODEL_NAME", "modelo_abandono_clientes")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"
# SHA del commit con que se construyó la imagen (build-arg GIT_SHA del Dockerfile).
IMAGE_VERSION = os.getenv("IMAGE_VERSION") or None

# request_id de la solicitud en curso; "-" fuera de una solicitud (arranque).
request_id_actual: ContextVar[str] = ContextVar("request_id", default="-")
REQUEST_ID_VALIDO = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class AgregarRequestId(logging.Filter):
    def filter(self, record):
        record.request_id = request_id_actual.get()
        return True


logger = logging.getLogger("churn_api")
logger.setLevel(logging.INFO)
logger.addFilter(AgregarRequestId())
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s request_id=%(request_id)s %(message)s")
    )
    logger.addHandler(_handler)
logger.propagate = False


def cargar_modelo():
    dagshub.init(
        repo_owner="Francopaz62",
        repo_name="customer-churn-ml",
        mlflow=True,
    )
    return mlflow.sklearn.load_model(MODEL_URI)


def obtener_run_id():
    """run_id de MLflow que generó la versión registrada; None si no se puede obtener."""
    try:
        return MlflowClient().get_model_version(MODEL_NAME, MODEL_VERSION).run_id
    except Exception:
        logger.warning("no se pudo obtener el run_id del modelo", exc_info=True)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.run_id = None
    try:
        app.state.model = cargar_modelo()
        app.state.run_id = obtener_run_id()
        logger.info(
            "servicio iniciado model=%s model_version=%s run_id=%s image_version=%s",
            MODEL_NAME,
            MODEL_VERSION,
            app.state.run_id,
            IMAGE_VERSION,
        )
    except Exception:
        logger.exception(
            "servicio iniciado sin modelo: no se pudo cargar model=%s model_version=%s",
            MODEL_NAME,
            MODEL_VERSION,
        )

    yield


app = FastAPI(
    title="Customer Churn API",
    description="API para predicción de abandono de clientes",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def registrar_solicitud(request: Request, call_next):
    entrante = request.headers.get("X-Request-ID", "")
    request_id = entrante if REQUEST_ID_VALIDO.match(entrante) else str(uuid.uuid4())
    token = request_id_actual.set(request_id)

    ruta = request.url.path
    inicio = perf_counter()
    codigo = 500

    try:
        respuesta = await call_next(request)
        codigo = respuesta.status_code
        respuesta.headers["X-Request-ID"] = request_id
        return respuesta
    finally:
        if ruta in {"/health", "/predict"}:
            logger.info(
                "solicitud metodo=%s ruta=%s estado=%s duracion_ms=%.1f",
                request.method,
                ruta,
                codigo,
                (perf_counter() - inicio) * 1000,
            )
        request_id_actual.reset(token)


@app.get("/health")
def health(request: Request):
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="El modelo no está disponible")

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "run_id": request.app.state.run_id,
        "image_version": IMAGE_VERSION,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput, request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="El modelo no está disponible")

    inicio = perf_counter()
    try:
        resultado = predict_customer(
            model=model,
            customer_data=customer.model_dump(),
            model_version=MODEL_VERSION,
        )
    except Exception:
        logger.exception("falló la predicción model_version=%s", MODEL_VERSION)
        raise HTTPException(
            status_code=500,
            detail="No se pudo completar la predicción",
        ) from None

    logger.info(
        "prediccion model_version=%s duracion_ms=%.1f",
        MODEL_VERSION,
        (perf_counter() - inicio) * 1000,
    )
    return {**resultado, "request_id": request_id_actual.get()}
