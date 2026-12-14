# API de scoring (semana 6). El modelo NO va en la imagen: se monta el paquete de servicio
# exportado del registro (`credit-risk export-serving --alias champion --out serving_model`).
# Así la misma imagen sirve cualquier versión y promover = mover el alias y reexportar.
#
#   docker build -f docker/Dockerfile -t credit-risk-api .
#   docker run -p 8000:8000 -v "$PWD/serving_model:/srv/model:ro" credit-risk-api
FROM python:3.12-slim

# LightGBM necesita la runtime de OpenMP
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    SERVING_DIR=/srv/model MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app

# Mismas versiones que desarrollo y CI: el pyfunc se registró con ellas (MLflow, LightGBM,
# scikit-learn del calibrador)
COPY requirements/ci-py312.txt requirements/ci-py312.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -c requirements/ci-py312.txt ".[serving]"

RUN useradd --create-home --uid 10001 api
USER api

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "credit_risk.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
