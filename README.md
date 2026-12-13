# Customer Churn ML

Proyecto integrador: Laboratorio de Minería de Datos (ISTEA, 2.º cuatrimestre 2026).

Servicio de predicción de abandono de clientes (*customer churn*) para una
empresa de telecomunicaciones: datos versionados con DVC, experimentos y
registro de modelos con MLflow sobre DagsHub, API REST con FastAPI, imagen
Docker publicada en GHCR mediante GitHub Actions, despliegue con Docker
Compose y monitoreo de data drift con Evidently.

## Contenido

1. [Problema de negocio y objetivo de ML](#1-problema-de-negocio-y-objetivo-de-ml)
2. [Dataset y variable objetivo](#2-dataset-y-variable-objetivo)
3. [Modelos, métricas y elección](#3-modelos-métricas-y-elección)
4. [Estructura del repositorio](#4-estructura-del-repositorio)
5. [Instalación](#5-instalación)
6. [Entrenamiento, MLflow y DagsHub](#6-entrenamiento-mlflow-y-dagshub)
7. [Tests](#7-tests)
8. [API: /health y /predict](#8-api-health-y-predict)
9. [Ejecución con Docker Compose](#9-ejecución-con-docker-compose)
10. [CI/CD y GHCR](#10-cicd-y-ghcr)
11. [Deployment y actualización en Linux](#11-deployment-y-actualización-en-linux)
12. [Logging, health check y drift](#12-logging-health-check-y-drift)
13. [Limitaciones conocidas](#13-limitaciones-conocidas)
14. [Runbook](#14-runbook)

---

## 1. Problema de negocio y objetivo de ML

Retener a un cliente cuesta menos que conseguir uno nuevo. El área de
retención necesita saber **qué clientes tienen mayor probabilidad de darse de
baja** para contactarlos antes (ofertas, cambio de plan, soporte).

**Objetivo de ML:** clasificación binaria. Dado el perfil de un cliente
(datos demográficos, servicios contratados, contrato y facturación), estimar
la probabilidad de que abandone y asignarle un nivel de riesgo para priorizar
la gestión.

## 2. Dataset y variable objetivo

- Archivo: `data/raw/customer_churn_historical.csv`, versionado con DVC
  (`data/raw/customer_churn_historical.csv.dvc`) y almacenado en el remoto de
  DagsHub.
- 7043 clientes y 21 columnas: `customerID`, 19 predictores y el objetivo.
- Predictores numéricos: `tenure` (meses de antigüedad), `MonthlyCharges`,
  `TotalCharges`; `SeniorCitizen` es 0/1. El resto son categóricos (contrato,
  servicios de internet y teléfono, método de pago, etc.).
- **Objetivo:** `Churn` (`Yes`/`No`). Tasa de abandono: 26,4 %, por lo que
  las clases están desbalanceadas.
- `TotalCharges` tiene 26 valores faltantes, en clientes nuevos. El
  preprocesamiento los imputa con 0.

El análisis exploratorio está en `notebooks/01_eda_y_modelos.ipynb`.

## 3. Modelos, métricas y elección

Preprocesamiento (`src/features/preprocess.py`): numéricas con imputación
constante (0) y `StandardScaler`; categóricas con imputación por la moda y
`OneHotEncoder(handle_unknown="ignore")`. El preprocesamiento y el
clasificador forman un único `Pipeline` de scikit-learn, que es lo que se
registra y se sirve.

Particiones estratificadas con `random_state=42`: 20 % reservado como prueba
y, del 80 % restante, un 25 % como validación (1409 clientes). La comparación
(`src/training/comparacion_modelos.py`) dio en **validación**:

| Modelo | Precisión Yes | Recall Yes | F1 Yes | ROC-AUC |
|---|---:|---:|---:|---:|
| Baseline mayoritario | 0,000 | 0,000 | 0,000 | 0,500 |
| Regresión logística inicial | 0,651 | 0,477 | 0,551 | 0,822 |
| Bosque aleatorio inicial | 0,618 | 0,396 | 0,483 | 0,794 |
| Regresión logística con regularización | 0,650 | 0,466 | 0,543 | 0,823 |
| **Regresión logística con clases balanceadas** | 0,495 | **0,774** | **0,604** | 0,821 |
| Bosque aleatorio con profundidad limitada | 0,670 | 0,377 | 0,483 | 0,810 |

**Modelo elegido:** regresión logística con `class_weight="balanced"`,
registrada en MLflow como `modelo_abandono_clientes`, versión 1 (run
`logistica_clases_balanceadas`, Run ID `01744985dee54171858142d2627bd893`,
commit `19d588e`).

**Justificación: el costo del falso negativo.** Un falso negativo es un
cliente que abandona y el modelo no detecta: se pierde el ingreso futuro de
ese cliente sin haber tenido la oportunidad de retenerlo. Un falso positivo
es un contacto de retención a alguien que se iba a quedar, con un costo mucho
menor (una llamada, un descuento). Por eso se prioriza el **recall** de la
clase `Yes`:

- el modelo balanceado detectó 287 de los 371 abandonos de validación (dejó
  84 sin detectar), contra 177 detectados (194 sin detectar) de la regresión
  logística inicial;
- a cambio, las falsas alarmas suben de 95 a 293;
- el ROC-AUC prácticamente no cambia (0,821 contra 0,822): el modelo ordena
  igual de bien, pero clasifica más clientes como riesgosos.

Este balance supone que contactar a un cliente que permanece cuesta bastante
menos que perder a uno que abandona; es una prioridad de negocio que se debe
confirmar antes de usarlo en una campaña real. Las métricas son de
validación; el conjunto de prueba no se usó para elegir el modelo.

**Niveles de riesgo** (`src/inference/predict.py`), sobre la probabilidad de
`Yes`:

| Nivel | Probabilidad | Uso sugerido |
| --- | --- | --- |
| `LOW` | < 0,30 | sin acción |
| `MEDIUM` | ≥ 0,30 y < 0,60 | acciones de bajo costo (email, oferta automática) |
| `HIGH` | ≥ 0,60 | contacto prioritario del equipo de retención |

Los niveles permiten que retención priorice la gestión según la capacidad
del equipo, sin depender solo del corte de 0,5 que usa `prediction`.

## 4. Estructura del repositorio

```
app/                      API FastAPI (main.py) y esquemas Pydantic (schemas.py)
src/data/                 carga del dataset y separación X / y
src/features/             preprocesamiento (ColumnTransformer)
src/training/             entrenamiento inicial y comparación de modelos (MLflow)
src/inference/            predicción y niveles de riesgo
tests/                    tests offline de la API y de la inferencia
monitoring/               reporte de data drift con Evidently y su interpretación
notebooks/                EDA y modelos
data/raw/                 dataset versionado con DVC (.dvc)
Dockerfile, compose.yaml  imagen y despliegue
.github/workflows/        CI/CD (ci-cd.yml)
requirements.txt          dependencias de la API, el entrenamiento y los tests
requirements-monitoring.txt  dependencias del reporte de drift (Evidently)
```

## 5. Instalación

Requiere Python 3.12 (la versión de la imagen y del CI).

Linux / macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Acceso a DagsHub.** Los datos (DVC) y el modelo (MLflow) están en
<https://dagshub.com/Francopaz62/customer-churn-ml>. Hay que ser colaborador
invitado; se pide acceso al propietario. El token se genera en DagsHub en
`Perfil → Settings → Tokens → Generate New Token`. **No se guarda ni se
publica en Git.**

Credenciales de DVC (quedan en `.dvc/config.local`, excluido de Git):

```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <usuario_de_DagsHub>
dvc remote modify origin --local password <token_de_DagsHub>
dvc pull
```

Para MLflow, `dagshub.init()` toma el token de la variable de entorno
`DAGSHUB_USER_TOKEN`:

```bash
IFS= read -r -s -p "Token de DagsHub: " DAGSHUB_USER_TOKEN; echo
export DAGSHUB_USER_TOKEN
```

## 6. Entrenamiento, MLflow y DagsHub

```bash
dvc pull                                   # dataset desde el remoto de DagsHub
python -m src.training.train               # modelo inicial (regresión logística)
python -m src.training.comparacion_modelos # comparación de los 6 modelos
```

Ambos scripts llaman a `dagshub.init(repo_owner="Francopaz62",
repo_name="customer-churn-ml", mlflow=True)`, que apunta el tracking de
MLflow al servidor de DagsHub. Cada modelo queda como un run con sus
parámetros, métricas de validación, matriz de confusión y el `Pipeline`
completo como artefacto. Los runs se ven en
<https://dagshub.com/Francopaz62/customer-churn-ml/experiments>.

El run elegido se registró en el **Model Registry** como
`modelo_abandono_clientes` versión 1. La API no lee archivos locales: al
arrancar descarga `models:/<MODEL_NAME>/<MODEL_VERSION>` desde ese registro.
Para desplegar otro modelo basta con registrar una nueva versión y cambiar
`MODEL_VERSION`, sin reconstruir la imagen.

## 7. Tests

```bash
python -m pytest -v
```

Los tests son offline: no necesitan red ni token, porque la carga del modelo
se reemplaza por dobles de prueba. Cubren:

- `/health` (incluidos `run_id` e `image_version`) y `/predict` con entrada
  válida, entrada inválida (422), modelo no disponible (503) y error de
  predicción (500);
- `request_id`: generado, respetado si viene en `X-Request-ID`, reemplazado
  si es inválido, presente en el header, el cuerpo y los logs; el cuerpo de
  la solicitud no aparece en los logs;
- niveles de riesgo y sus límites;
- un `Pipeline` real (`build_preprocessor` + `LogisticRegression`)
  entrenado con datos sintéticos, con `TotalCharges` nulo y omitido.

## 8. API: /health y /predict

Ejecución local (sin Docker), con `DAGSHUB_USER_TOKEN` exportado:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Documentación interactiva: <http://127.0.0.1:8000/docs>.

### GET /health

`200` cuando el modelo está cargado; `503` si no se pudo cargar.

```json
{
  "status": "ok",
  "model": "modelo_abandono_clientes",
  "model_version": "1",
  "run_id": "01744985dee54171858142d2627bd893",
  "image_version": "<SHA del commit de la imagen>"
}
```

- `run_id`: run de MLflow que generó la versión registrada. Se consulta al
  cargar el modelo; si la consulta falla vale `null` y la API arranca igual.
- `image_version`: SHA del commit con que se construyó la imagen (build-arg
  `GIT_SHA`). Vale `null` fuera de una imagen construida por el CI.

### POST /predict

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 89.90, "TotalCharges": 1078.80
  }'
```

Respuesta (ejemplo ilustrativo de la forma; los valores dependen del modelo):

```json
{
  "prediction": "CHURN",
  "probability": 0.87,
  "risk_level": "HIGH",
  "model_version": "1",
  "request_id": "3f1c2a9e-..."
}
```

- La entrada se valida con Pydantic: categorías fuera de las permitidas,
  `SeniorCitizen` distinto de 0/1 o valores negativos devuelven `422`.
- `TotalCharges` es opcional (puede ser `null` u omitirse, como en clientes
  nuevos); se imputa igual que en el entrenamiento.
- Toda respuesta incluye el header `X-Request-ID`. Si el cliente envía un
  `X-Request-ID` válido (hasta 64 caracteres: letras, números, `.`, `_`, `-`)
  se respeta; si no, se genera un UUID.

## 9. Ejecución con Docker Compose

`compose.yaml` define el servicio `api`:

- imagen `ghcr.io/francopaz62/customer-churn-ml:v1.0.0` por defecto,
  sobrescribible con la variable `CHURN_IMAGE`;
- `restart: unless-stopped` y health check sobre `/health`;
- variables `DAGSHUB_USER_TOKEN` (obligatoria), `MODEL_NAME` (por defecto
  `modelo_abandono_clientes`) y `MODEL_VERSION` (por defecto `1`);
- puerto publicado solo en `127.0.0.1:8000`; para exponerlo hacia afuera se
  recomienda un proxy inverso con HTTPS.

La imagen (`Dockerfile`) se basa en `python:3.12-slim`, corre con el usuario
sin privilegios `appuser` e incluye un `HEALTHCHECK` que llama a `/health` con
`urllib` (sin instalar `curl`). Como el modelo se descarga al arrancar, el
health check tiene un período de gracia de 90 s.

Compose lee automáticamente un archivo `.env` ubicado junto a `compose.yaml`.
Crearlo sin que el token quede en el historial del shell:

```bash
umask 077
IFS= read -r -s -p "Token de DagsHub: " t; echo
printf 'DAGSHUB_USER_TOKEN=%s\n' "$t" > .env; unset t
```

`.env` está en `.gitignore` y en `.dockerignore`: no se versiona ni entra en
la imagen.

Imagen publicada:

```bash
docker compose pull
docker compose up -d --no-build
```

Imagen construida localmente (por ejemplo, para probar cambios):

```bash
CHURN_IMAGE=customer-churn-api:local docker compose up -d --build
```

En una construcción local `image_version` queda en `null`, salvo que se
construya con `docker build --build-arg GIT_SHA=$(git rev-parse HEAD) ...`.

## 10. CI/CD y GHCR

Workflow: `.github/workflows/ci-cd.yml`.

| Evento | `pruebas` | `publicar` |
| --- | --- | --- |
| `pull_request` | sí | no |
| push a `main` | sí | sí: `sha-<sha corto>` |
| push de un tag `v*` | sí | sí: `sha-<sha corto>` y `vX.Y.Z` |

- `publicar` tiene `needs: pruebas`: si un test falla, no se publica nada.
- Las etiquetas las calcula `docker/metadata-action`; la imagen se construye y
  publica con `docker/build-push-action` y recibe `GIT_SHA` como build-arg.
- Permisos mínimos: `contents: read` y, solo en `publicar`,
  `packages: write`. El login a GHCR usa el `GITHUB_TOKEN` del workflow.
- Las imágenes quedan en `ghcr.io/francopaz62/customer-churn-ml`.

**Release.** Con el código final en `main`:

```bash
git checkout main && git pull
git tag -a v1.0.0 -m "Entrega final"
git push origin v1.0.0
```

El push del tag publica `ghcr.io/francopaz62/customer-churn-ml:v1.0.0`. Luego
se puede crear el release en GitHub a partir del tag.

## 11. Deployment y actualización en Linux

Requisitos del servidor: Docker Engine con el plugin Docker Compose y
acceso de salida a `ghcr.io` y `dagshub.com`. Si el paquete de GHCR es
privado, antes hay que ejecutar `docker login ghcr.io` con un token de GitHub
con permiso `read:packages`.

**Primer despliegue:**

```bash
git clone https://github.com/Francopaz62/customer-churn-ml.git
cd customer-churn-ml
git checkout v1.0.0
# crear .env con el token (ver sección 9)
docker compose pull
docker compose up -d --no-build
docker compose ps        # esperar STATUS "healthy"
curl -i http://127.0.0.1:8000/health
```

**Actualizar la imagen** (nueva versión publicada, por ejemplo `v1.1.0`):

```bash
echo 'CHURN_IMAGE=ghcr.io/francopaz62/customer-churn-ml:v1.1.0' >> .env
docker compose pull && docker compose up -d --no-build
```

**Cambiar el modelo** (nueva versión en el Model Registry, sin cambiar la
imagen): agregar `MODEL_VERSION=2` en `.env` y ejecutar
`docker compose up -d --no-build`, que recrea el contenedor.

**Volver atrás:** poner en `CHURN_IMAGE` (o `MODEL_VERSION`) el valor anterior
y repetir `docker compose pull && docker compose up -d --no-build`. Por eso
las imágenes se publican con tags explícitos y no solo con `latest`.

Si el usuario no pertenece al grupo `docker`, anteponer `sudo` a los
comandos; con `.env` no hace falta `--preserve-env`.

## 12. Logging, health check y drift

**Logs.** La API escribe a stdout (los ve `docker compose logs`). Cada línea
incluye `request_id`; fuera de una solicitud vale `-`. Se registra:

- el inicio del servicio, con `model`, `model_version`, `run_id` e
  `image_version` (o el error, si el modelo no carga);
- cada solicitud a `/health` y `/predict`: método, ruta, código HTTP y
  `duracion_ms`;
- cada predicción: `model_version` y `duracion_ms`;
- los errores, con su traza.

**No se registra el cuerpo de la solicitud** (datos del cliente). Ejemplo de
formato (corrida local con un modelo de prueba):

```text
2026-12-13 16:16:38,468 INFO request_id=- servicio iniciado model=modelo_abandono_clientes model_version=1 ...
2026-12-13 16:16:38,471 INFO request_id=48982655-bba0-4a77-b39b-1bf4936692fd prediccion model_version=1 duracion_ms=0.1
2026-12-13 16:16:38,472 INFO request_id=48982655-bba0-4a77-b39b-1bf4936692fd solicitud metodo=POST ruta=/predict estado=200 duracion_ms=2.2
```

Para seguir una solicitud: tomar el `X-Request-ID` de la respuesta y buscarlo
con `docker compose logs api | grep <request_id>`.

**Health check.** `/health` devuelve `503` si el modelo no cargó. Docker marca
el contenedor como `unhealthy` después de 3 fallos seguidos; se ve en
`docker compose ps`. `restart: unless-stopped` reinicia el contenedor si el
proceso termina, pero no si solo está `unhealthy`: en ese caso hay que revisar
los logs (ver runbook).

**Data drift.** `monitoring/drift_report.py` compara el dataset de
entrenamiento con un lote de producción simulado y genera
`monitoring/reports/drift_report.html` con Evidently:

```bash
dvc pull
python -m pip install -r requirements-monitoring.txt
python monitoring/drift_report.py
```

Resultado, interpretación y acción propuesta en
[`monitoring/README.md`](monitoring/README.md). En resumen: hay drift en
`tenure`, `MonthlyCharges` y `TotalCharges`; el aumento de contratos mes a mes
queda justo debajo del umbral. El drift dispara una investigación y una
medición de performance con datos etiquetados; no implica reentrenar por sí
solo.

## 13. Limitaciones conocidas

- **Dependencia de DagsHub al arrancar.** El modelo se descarga del registro
  en cada inicio: sin red o con un token inválido la API arranca sin modelo y
  responde `503`. El contenedor queda en marcha; hay que corregir el token o la
  conectividad y reiniciarlo.
- **Métricas de validación.** Las métricas reportadas son de validación; no
  hay una evaluación final informada sobre el conjunto de prueba.
- **Probabilidades no calibradas.** `class_weight="balanced"` desplaza las
  probabilidades hacia arriba: sirven para ordenar y para los niveles de
  riesgo, no deben leerse como probabilidades reales de abandono.
- **Dos cortes distintos.** `prediction` usa el corte 0,5 del modelo y
  `risk_level` usa 0,30 y 0,60: un cliente con 0,55 es `CHURN` con riesgo
  `MEDIUM`.
- **Drift simulado.** No hay tráfico real ni se guardan las entradas, así que
  el reporte de drift muestra el procedimiento, no el estado de producción.
  Tampoco se mide concept drift (requiere etiquetas).
- **Sin autenticación.** La API no tiene autenticación ni límite de
  solicitudes; por eso el puerto se publica solo en `127.0.0.1`.
- **Un solo proceso.** Uvicorn corre con un worker; no se hicieron pruebas de
  carga.
- **Imagen grande.** `requirements.txt` incluye dependencias de entrenamiento
  (DVC, MLflow completo, DagsHub) que la API usa solo en parte.

## 14. Runbook

Comandos desde la carpeta que contiene `compose.yaml` y `.env` (anteponer
`sudo` si hace falta).

| Acción | Comando |
| --- | --- |
| Levantar | `docker compose up -d --no-build` |
| Estado y health | `docker compose ps` |
| Logs recientes | `docker compose logs --tail=100 api` |
| Seguir logs | `docker compose logs -f api` |
| Probar health | `curl -i http://127.0.0.1:8000/health` |
| Detener y eliminar el contenedor | `docker compose down` |
| Actualizar a la imagen configurada | `docker compose pull && docker compose up -d --no-build` |
| Reiniciar | `docker compose restart api` |

**Problemas frecuentes**

| Síntoma | Causa probable | Qué hacer |
| --- | --- | --- |
| `required variable DAGSHUB_USER_TOKEN is missing a value` | no existe `.env` o no tiene el token | crear `.env` (sección 9) |
| `/health` responde `503`, contenedor `unhealthy` | el modelo no cargó | buscar `servicio iniciado sin modelo` en los logs; revisar el token, el acceso a DagsHub y `MODEL_NAME`/`MODEL_VERSION`; luego `docker compose restart api` |
| `docker compose pull` falla con `denied` o `unauthorized` | paquete privado en GHCR | `docker login ghcr.io` con un token con `read:packages` |
| `/predict` responde `500` | error al predecir | buscar el `request_id` de la respuesta en los logs para ver la traza |
| `/predict` responde `422` | entrada inválida | el detalle de la respuesta indica qué campo falló |
