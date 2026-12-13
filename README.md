## Entrega final: ejecución con Docker y monitoreo

GitHub Actions ejecuta las pruebas y, si pasan, publica la imagen de la API en GitHub Container Registry (GHCR). Cada imagen se etiqueta con el SHA completo del commit. El ejemplo usa la imagen del commit que incorporó el monitoreo.

### Ejecutar la imagen publicada

Se necesita Docker Engine con el complemento Docker Compose y un token personal de DagsHub con acceso al repositorio `Francopaz62/customer-churn-ml`. La API usa ese token para descargar el modelo registrado en MLflow al arrancar. No guardes el token en el repositorio.

Desde la raíz del proyecto, donde está `compose.yaml`, ejecutá en Bash:

```bash
export CHURN_IMAGE=ghcr.io/francopaz62/customer-churn-ml:6c1421f0ab306b86906f0bb395072d4fa2e33c87

IFS= read -r -s -p "Token de DagsHub: " DAGSHUB_USER_TOKEN; echo
export DAGSHUB_USER_TOKEN

sudo docker pull "$CHURN_IMAGE"
sudo --preserve-env=CHURN_IMAGE,DAGSHUB_USER_TOKEN docker compose up -d --no-build
```

El token no se muestra mientras lo pegás. Estos comandos usan `sudo`, como en la prueba en Ubuntu sobre WSL 2. Si tu usuario ya puede ejecutar Docker sin `sudo`, omití `sudo` y `--preserve-env=...`.

### Verificar la API y consultar los logs

```bash
curl -i http://127.0.0.1:8000/health
```

Cuando el modelo esté cargado, `/health` devuelve `200 OK` con el nombre y la versión del modelo. Para probar `/predict`, usá el ejemplo de la sección anterior en [Swagger](http://127.0.0.1:8000/docs). Una entrada válida devuelve `200`; un JSON vacío (`{}`) devuelve `422`.

```bash
sudo --preserve-env=CHURN_IMAGE,DAGSHUB_USER_TOKEN docker compose logs --tail=40 api
```

Para `/health` y `/predict`, el monitoreo registra el método, la ruta, el código HTTP y la duración en milisegundos. No registra el cuerpo de la solicitud. Ejemplo de la prueba local en Ubuntu sobre WSL 2:

```text
solicitud metodo=POST ruta=/predict estado=422 duracion_ms=16.1
solicitud metodo=POST ruta=/predict estado=200 duracion_ms=264.1
```

# Customer Churn ML

Proyecto Integrador — Laboratorio de Minería de Datos (ISTEA, 2do cuatrimestre 2026)

Sistema de predicción de abandono de clientes (Customer Churn) para una empresa de
telecomunicaciones. Clasificación binaria (Yes/No) con scikit-learn, versionado de
datos con DVC, tracking de experimentos con MLflow, y despliegue como servicio REST
con FastAPI (etapas siguientes).

## Estado actual
Entrega 1 en finalizada: EDA completo, pipeline de preprocesamiento y comparación de
6 modelos (baseline, lineal, árboles) registrados con MLflow.

## Reproducir el modelo inicial

Desde la carpeta principal del proyecto, crear un entorno virtual e instalar
las dependencias:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

El acceso al proyecto en DagsHub requiere ser colaborador invitado. No alcanza
con que el repositorio esté marcado como público; se debe solicitar acceso al
propietario en:

https://dagshub.com/Francopaz62/customer-churn-ml

Una vez obtenido el acceso, configurar las credenciales de DVC localmente.
Estas credenciales se guardan en `.dvc/config.local`, archivo excluido de Git:

    .\.venv\Scripts\dvc.exe remote modify origin --local auth basic
    .\.venv\Scripts\dvc.exe remote modify origin --local user <tu_usuario_de_DagsHub>
    .\.venv\Scripts\dvc.exe remote modify origin --local password <tu_token_de_DagsHub>

El token se genera en DagsHub desde:

`Perfil → Settings → Tokens → Generate New Token`

No se debe guardar ni publicar el token en Git.

Finalmente, recuperar el dataset y ejecutar el entrenamiento:

    .\.venv\Scripts\dvc.exe pull
    .\.venv\Scripts\python.exe -m src.training.train
```

`dvc pull` recupera el conjunto de datos histórico desde el remoto configurado; requiere acceso a ese remoto. El entrenamiento usa una división estratificada de 80 % para entrenar y 20 % para evaluar, con `random_state=42`.

Las ejecuciones se registran en DagsHub (no localmente). Para verlas, abrir:

https://dagshub.com/Francopaz62/customer-churn-ml/experiments

El modelo inicial obtuvo ROC-AUC de 0,812 y recall de 0,446 para la clase `Yes`.

## Comparación y selección del modelo

Se separó un 20 % de los datos como conjunto de prueba. Con el 80 % restante se hizo otra división para ajustar los modelos y compararlos sobre un conjunto de validación de 1409 clientes. Las divisiones fueron estratificadas y se utilizó `random_state=42`. La comparación se ejecuta con:

```powershell
.\.venv\Scripts\python.exe -m src.training.comparacion_modelos
```

| Modelo | Precisión Yes | Recall Yes | F1 Yes | ROC-AUC |
|---|---:|---:|---:|---:|
| Baseline mayoritario | 0,000 | 0,000 | 0,000 | 0,500 |
| Regresión logística inicial | 0,651 | 0,477 | 0,551 | 0,822 |
| Bosque aleatorio inicial | 0,618 | 0,396 | 0,483 | 0,794 |
| Regresión logística con regularización | 0,650 | 0,466 | 0,543 | 0,823 |
| Regresión logística con clases balanceadas | 0,495 | 0,774 | 0,604 | 0,821 |
| Bosque aleatorio con profundidad limitada | 0,670 | 0,377 | 0,483 | 0,810 |

Se eligió como candidato la **regresión logística con clases balanceadas**, registrada en MLflow como `modelo_abandono_clientes`, versión 1. Su ejecución de origen es `logistica_clases_balanceadas` (Run ID `01744985dee54171858142d2627bd893`, commit `19d588e`).

En validación detectó 287 de los 371 clientes que abandonaron y dejó 84 sin detectar. La regresión logística inicial detectó 177 y dejó 194 sin detectar. Elegir el modelo balanceado permite identificar más posibles abandonos, pero también aumenta las falsas alarmas de 95 a 293. La elección supone que contactar a un cliente que finalmente permanece tiene un costo menor que no detectar a uno que abandona. Esa prioridad de negocio debe confirmarse antes de usar el modelo en una campaña real.

Estas métricas corresponden a **validación**; no son resultados del conjunto de prueba final.

---

## Segundo Parcial - API de inferencia

En esta etapa se convirtió el modelo seleccionado en la Entrega 1 en una aplicación de inferencia mediante FastAPI.

### Modelo utilizado

- Modelo: `modelo_abandono_clientes`
- Versión en MLflow Model Registry: `1`
- Algoritmo: Regresión Logística con clases balanceadas
- Registry: MLflow sobre DagsHub

La aplicación recupera el modelo registrado desde DagsHub/MLflow al iniciar el servicio.

### Instalación

Se recomienda utilizar un entorno virtual:

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

En Google Colab puede utilizarse `virtualenv` si `python -m venv` falla.

### Autenticación con DagsHub

La aplicación utiliza DagsHub como backend remoto de MLflow.

La conexión se realiza mediante `dagshub.init()` sobre:

- Owner: `Francopaz62`
- Repository: `customer-churn-ml`

Para acceder al Model Registry es necesario autenticarse en DagsHub.
Las credenciales y tokens no deben almacenarse en el repositorio.

### Ejecutar los tests

    python -m pytest -v

La suite incluye pruebas de `/health`, `/predict`, validación de entradas,
estructura de respuesta, niveles de riesgo y lógica de inferencia.

### Ejecutar la API

    uvicorn app.main:app --host 0.0.0.0 --port 8000

### GET /health

Ejemplo de respuesta:

    {
      "status": "ok",
      "model": "modelo_abandono_clientes",
      "model_version": "1"
    }

### POST /predict

La API devuelve:

- `prediction`
- `probability`
- `risk_level`
- `model_version`

Ejemplo:

    {
      "prediction": "CHURN",
      "probability": 0.94,
      "risk_level": "HIGH",
      "model_version": "1"
    }

### Niveles de riesgo

- `LOW`: probabilidad menor a 0.30
- `MEDIUM`: probabilidad entre 0.30 y 0.59
- `HIGH`: probabilidad igual o mayor a 0.60

### Validación con Pydantic

Los contratos de entrada y salida están implementados con Pydantic.
Las entradas categóricas inválidas producen una respuesta HTTP `422`.

### Swagger / OpenAPI

Con la API en ejecución:

- Swagger: http://localhost:8000/docs
- OpenAPI: http://localhost:8000/openapi.json

