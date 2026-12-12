.PHONY: help lint test format rfix up down experiments promote
.DEFAULT_GOAL := help

UV := uv run
path ?= .
COMPOSE ?= docker compose

# make promote v=3 | best=1 | rollback=1
PROMOTE_ARGS := $(if $(v),--version $(v),$(if $(best),--best,$(if $(rollback),--rollback)))

help:
	@echo Available commands:
	@echo "  make lint      - Check code style with ruff"
	@echo "  make test      - Run unit tests with pytest"
	@echo "  make up        - Build and start the whole Docker stack"
	@echo "  make down      - Stop the Docker stack"
	@echo "  make experiments - Run the 5-config MLflow sweep"
	@echo "  make promote v=3 | best=1 | rollback=1 - Move @production"

lint:
	$(UV) ruff check .

test:
	$(UV) pytest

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
