.PHONY: help pipeline lint test format rfix up down experiments promote \
	train gate onnx dvc-setup data-push data-pull \
	monitor monitor-serve simulate-drift \
	loadtest loadtest-up loadtest-down simulate \
	k8s-create k8s-load k8s-metrics k8s-db k8s-deploy k8s-status k8s-loadtest k8s-delete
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
	@echo "  make simulate [split=...] [url=...] [rate=20] [duration=60 | rows=1000] - Replay rows"
	@echo "  make simulate-drift [rows=1000] - Replay the drift split against the API"
	@echo "  make monitor | monitor-serve [interval=120] [config=...] - Check drift once | on a schedule"
	@echo "  make k8s-create | k8s-load | k8s-metrics | k8s-db | k8s-deploy"
	@echo "  make k8s-status | k8s-loadtest | k8s-delete - Kubernetes on kind"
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
# 127.0.0.1, not localhost: on Windows localhost tries IPv6 first, adding 2 s per connection.
host ?= http://127.0.0.1:8001

loadtest-up:
	$(LOADTEST_COMPOSE) up -d --build --wait --no-deps loadtest-db
	$(LOADTEST_COMPOSE) up -d --no-deps loadtest-api

loadtest:
	$(UV) locust -f loadtest/locustfile.py --headless -H $(host) -u $(users) -r 100 -t $(duration) --reset-stats

loadtest-down:
	$(LOADTEST_COMPOSE) rm -sfv loadtest-api loadtest-db

# Replays a parquet split against /predict. The default url writes to the real prediction_logs.
split ?= data/processed/transactions_v2.parquet
url ?= http://127.0.0.1:8000
rate ?= 20

# duration and rows are read from the command line only: `duration` has a load-test default.
simulate:
	$(UV) python scripts/simulate_traffic.py --split $(split) --url $(url) --rate $(rate) \
		$(if $(filter command line,$(origin duration)),--duration $(duration),$(if $(rows),--rows $(rows)))

# Not $(MAKE): GnuWin32's path has spaces.
simulate-drift: split = data/processed/transactions_drift_v3.parquet
simulate-drift: simulate

# The monitor runs on the host: it needs the data, DVC and MinIO of this clone.
# PYTHONUTF8: MLflow prints emoji, which a cp1252 Windows console cannot encode.
monitor monitor-serve: export PREFECT_API_URL := $(PREFECT_API_URL)
monitor monitor-serve: export PYTHONUTF8 := 1
monitor monitor-serve: export PYTHONPATH := .

MONITOR_ARGS = $(if $(config),--config $(config))

monitor:
	$(UV) python -m pipelines.monitor_pipeline $(MONITOR_ARGS)

monitor-serve:
	$(UV) python -m pipelines.monitor_pipeline --serve $(MONITOR_ARGS) $(if $(interval),--interval $(interval))

KIND_CLUSTER := fraudguard
KUBECTL = kubectl --context kind-$(KIND_CLUSTER)
METRICS_SERVER_URL = https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.8.0/components.yaml
# Default: the throwaway database of the load test (`make k8s-db`), not the real one.
K8S_DATABASE_URL ?= postgresql+psycopg://loadtest:loadtest@host.docker.internal:5433/loadtest

k8s-create:
	kind create cluster --config infra/k8s/kind-cluster.yaml

# Without provenance attestations, which `kind load` can fail on with the containerd store.
k8s-load:
	docker build --provenance=false -f Dockerfile.serve -t fraudguard-api:latest .
	kind load docker-image fraudguard-api:latest --name $(KIND_CLUSTER)

# kind's kubelets have self-signed certificates, hence the patch.
k8s-metrics:
	$(KUBECTL) apply -f $(METRICS_SERVER_URL)
	$(KUBECTL) patch deployment metrics-server -n kube-system --type=json --patch-file infra/k8s/metrics-server-patch.json
	$(KUBECTL) rollout status deployment/metrics-server -n kube-system --timeout=180s

k8s-db:
	$(LOADTEST_COMPOSE) up -d --wait --no-deps loadtest-db

k8s-deploy:
	$(KUBECTL) create secret generic fraudguard-api --from-literal=DATABASE_URL=$(K8S_DATABASE_URL) --dry-run=client -o yaml | $(KUBECTL) apply -f -
	$(KUBECTL) apply -k infra/k8s
	$(KUBECTL) rollout restart deployment/fraudguard-api
	$(KUBECTL) rollout status deployment/fraudguard-api --timeout=300s

k8s-status:
	$(KUBECTL) get pods,hpa,service
	$(KUBECTL) top pods

k8s-loadtest: duration = 5m
k8s-loadtest: host = http://127.0.0.1:8080
k8s-loadtest: loadtest

k8s-delete:
	kind delete cluster --name $(KIND_CLUSTER)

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
