FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# Usuario sin privilegios; necesita home porque DagsHub/MLflow guardan caché ahí.
RUN useradd --create-home --uid 1000 appuser

COPY app/ app/
COPY src/ src/

# Commit con que se construyó la imagen; se expone en /health como image_version.
ARG GIT_SHA=""
ENV IMAGE_VERSION=$GIT_SHA

USER appuser

EXPOSE 8000

# /health responde 503 si el modelo no cargó: urlopen falla y el contenedor queda unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
