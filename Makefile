.PHONY: help pipeline lint test format rfix up down experiments promote \
	train gate onnx dvc-setup data-push data-pull \
	loadtest loadtest-up loadtest-down
.DEFAULT_GOAL := help

UV := uv run
path ?= .
COMPOSE ?= docker compose

# make promote v=3 | best=1 | rollback=1
PROMOTE_ARGS := $(if $(v),--version $(v),$(if $(best),--best,$(if $(rollback),--rollback)))
# make gate [v=3] [dry=1]
GATE_ARGS := $(if $(v),--version $(v)) $(if $(dry),--dry-run)
# make pipeline [dry=1]
PIPELINE_ARGS := $(if $(dry),--dry-run)
PREFECT_API_URL ?= http://localhost:4200/api
MINIO_ROOT_USER ?= minioadmin
MINIO_ROOT_PASSWORD ?= minioadmin

help:
	@echo Available commands:
	@echo "  make lint      - Check code style with ruff"
	@echo "  make test      - Run unit tests with pytest"
	@echo "  make up        - Build and start the whole Docker stack"
	@echo "  make down      - Stop the Docker stack"
	@echo "  make experiments - Run the 5-config MLflow sweep"
	@echo "  make promote v=3 | best=1 | rollback=1 - Move @production"
	@echo "  make train     - Train on the current data version"
	@echo "  make gate [v=3] [dry=1] - Promote only if better than @production"
	@echo "  make onnx v=12 - Add the ONNX file to existing version(s)"
	@echo "  make loadtest-up | loadtest [users=500] | loadtest-down - Load test on :8001"
	@echo "  make dvc-setup - Store local MinIO keys for DVC"
	@echo "  make data-push | data-pull - Sync the dataset with MinIO"
	@echo "  make pipeline [dry=1] - Prefect flow: data, train, register, gate"

lint:
	$(UV) ruff check .

test:
	$(UV) pytest -n 4 --dist loadfile

format:
	$(UV) ruff format $(path)

rfix:
	$(UV) ruff check --fix

up:
	$(COMPOSE) up --build -d

down:
	$(COMPOSE) down

experiments:
	$(UV) python scripts/run_experiments.py

promote:
	$(if $(PROMOTE_ARGS),,$(error Usage: make promote v=3 | best=1 | rollback=1))
	$(UV) python scripts/promote_model.py $(PROMOTE_ARGS)

train:
	$(UV) python -m src.models.train

# Exit code 3 means "rejected"; make then prints "Error 3", which is expected.
gate:
	$(UV) python scripts/evaluate_gate.py $(GATE_ARGS)

onnx:
	$(if $(v),,$(error Usage: make onnx v=12, or v="12 13"))
	$(UV) python scripts/export_onnx.py --version $(v)

# A separate API (port 8001) and in-memory database: load tests never touch real data.
LOADTEST_COMPOSE = $(COMPOSE) -f docker-compose.yml -f docker-compose.loadtest.yml --profile loadtest
users ?= 500
duration ?= 60s
host ?= http://localhost:8001

loadtest-up:
	$(LOADTEST_COMPOSE) up -d --build --wait --no-deps loadtest-db
	$(LOADTEST_COMPOSE) up -d --no-deps loadtest-api

loadtest:
	$(UV) locust -f loadtest/locustfile.py --headless -H $(host) -u $(users) -r 100 -t $(duration) --reset-stats

loadtest-down:
	$(LOADTEST_COMPOSE) rm -sfv loadtest-api loadtest-db

dvc-setup:
	$(UV) dvc remote modify --local minio access_key_id $(MINIO_ROOT_USER)
	$(UV) dvc remote modify --local minio secret_access_key $(MINIO_ROOT_PASSWORD)

pipeline: export PREFECT_API_URL := $(PREFECT_API_URL)
pipeline:
	$(UV) python -m pipelines.train_pipeline $(PIPELINE_ARGS)

data-push:
	$(UV) dvc push

data-pull:
	$(UV) dvc pull
