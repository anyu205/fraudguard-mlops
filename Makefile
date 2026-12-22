.PHONY: help pipeline lint test format rfix up down experiments promote \
	train gate dvc-setup data-push data-pull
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
