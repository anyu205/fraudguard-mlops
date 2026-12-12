# MLflow Tracking Server image. Also used by the "minio-init" job (needs python + boto3).
# Reference: docs/weeks/week-03/task-01-infra-minio-mlflow.html, section 6.
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

# Same MLflow version as mlflow-skinny in pyproject.toml
RUN pip install "mlflow==3.18.1" psycopg2-binary boto3

RUN useradd --system --create-home mlflow
USER mlflow

EXPOSE 5000

# docker-compose.yml overrides this with the full `mlflow server` command and flags.
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
