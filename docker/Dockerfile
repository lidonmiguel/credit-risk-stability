FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[gbdt,serving,tracking]"

# El modelo se monta en tiempo de ejecución (MLflow registry o volumen)
ENV MODEL_URI=models:/credit-risk-pd@champion
EXPOSE 8000

CMD ["uvicorn", "credit_risk.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
