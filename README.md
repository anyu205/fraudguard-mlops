# FraudGuard MLOps

An end-to-end, production-grade **Real-Time Credit Card Fraud Detection** MLOps system designed to run locally at **$0 cloud cost** using Docker Compose and local Kubernetes.

This project demonstrates how to jointly version and automate **Code**, **Data**, and **Models** across the full ML lifecycle: data validation, experiment tracking, model registry, gated promotion, CI/CD, low-latency ONNX serving, autoscaling, observability, and closed-loop drift-triggered retraining.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph DataLayer["Data & Versioning"]
        Raw["Raw Dataset (Kaggle)"] --> Prep["prepare_data.py (Time Split)"]
        Prep --> MinIO["MinIO (S3 Storage)"]
        DVC["DVC"] --- MinIO
    end

    subgraph TrainLayer["Training & Evaluation (Prefect)"]
        Val["Pandera Validation"] --> FE["Shared Feature Engineering"]
        FE --> Train["LightGBM Training + ONNX Export"]
        Train --> Gate["Model Evaluation Gate (PR-AUC & Latency)"]
        Gate --> MLflow["MLflow Tracking & Model Registry"]
        MLflow --- MinIO
    end

    subgraph ServeLayer["Serving & Autoscaling (Kubernetes)"]
        MLflow -->|Load Production Model| API["FastAPI + ONNX Runtime"]
        Client["Transaction Stream"] --> API
        API --> PG["PostgreSQL (Prediction Logs)"]
        HPA["K8s HPA (CPU > 70%)"] -.-> API
    end

    subgraph ObsLayer["Observability & Continuous Training"]
        API --> Prom["Prometheus"] --> Graf["Grafana Dashboard"]
        PG --> Evid["Evidently AI (Drift Detection)"]
        Evid -->|Drift > 30% Features| Val
    end
```

---

## Tech Stack

| Layer | Local Stack | Cloud Equivalent | Role |
| :--- | :--- | :--- | :--- |
| **Object Storage** | MinIO | Amazon S3 / GCS | Stores DVC datasets and MLflow model artifacts |
| **Database** | PostgreSQL + SQLAlchemy | Amazon RDS | Stores MLflow/Prefect metadata and real-time prediction logs |
| **Data & Model Versioning** | DVC + MLflow | SageMaker Registry | Versions dataset snapshots and manages model stages (`Staging` → `Production`) |
| **Data Validation** | Pandera | AWS Glue DataBrew | Enforces schema, types, and value constraints before train and serve |
| **Orchestration & CI/CD** | Prefect + GitHub Actions | Airflow + AWS CodePipeline | Automates linting, tests, training flows, and container builds |
| **Model Serving** | FastAPI + ONNX Runtime | Triton / SageMaker Endpoints | Serves real-time predictions with target p95 latency < 30 ms |
| **Orchestration Runtime** | Docker Compose + Kind/Minikube | AWS EKS / GKE | Containerizes services and autoscales API pods with HPA |
| **Observability** | Prometheus + Grafana + Evidently AI | CloudWatch + Arize AI | Tracks API golden signals and detects data drift to trigger retraining |

---

## Project Structure

```text
.
├── .github/workflows/          # GitHub Actions: lint, test, build/push the serving image
├── configs/                    # Hyperparameters, drift thresholds, environment configs
├── data/                       # Local data directory (raw/processed gitignored; .dvc tracked)
├── infra/
│   ├── k8s/                    # Kubernetes manifests (Deployment, Service, HPA)
│   └── monitoring/             # Prometheus config and Grafana dashboard JSON
├── pipelines/                  # Prefect flows (train_pipeline.py; drift monitoring in Week 8)
├── scripts/
│   ├── prepare_data.py         # Chronological data splitting and controlled drift injection
│   ├── build_dataset.py        # Writes the DVC-tracked dataset from chosen splits
│   ├── evaluate_gate.py        # Promotes a candidate only if it beats production
│   ├── promote_model.py        # Manual promotion and rollback
│   └── smoke_test_100.py       # End-to-end 100-request smoke test against /predict
├── src/
│   ├── data_validation/        # Pandera data schemas
│   ├── data_versioning/        # Dataset builder and data version check
│   ├── features/               # Shared feature engineering logic (train & serve)
│   ├── models/                 # LightGBM training, evaluation gate, and ONNX export
│   └── serving/                # FastAPI app, Pydantic schemas, PostgreSQL logging
├── tests/                      # Unit and integration tests (pytest)
├── Dockerfile.serve            # Multi-stage serving image (uv + python:3.11-slim, non-root)
├── docker-compose.yml          # Local stack (PostgreSQL, MinIO, MLflow, Prefect, FastAPI)
├── Makefile                    # Standardized developer & ops commands
├── pyproject.toml              # Project metadata and dependencies
└── uv.lock                     # Locked dependency graph for reproducibility
```

---

## Quickstart

### Prerequisites
* Python `3.11` (managed via [`uv`](https://docs.astral.sh/uv/))
* Docker Desktop (for upcoming container & orchestration stages)
* GNU Make (optional, for running `Makefile` shortcuts)

### 1. Install Dependencies
```bash
uv sync --frozen
```

### 2. Prepare Time-Ordered Datasets
Download the **Credit Card Fraud Detection** dataset (`creditcard.csv`) from Kaggle into `data/raw/creditcard.csv`, then run:

```bash
uv run python scripts/prepare_data.py --input data/raw/creditcard.csv --output-dir data/processed --seed 42
```

This chronologically splits the 284,807 transactions into three Parquet datasets to avoid temporal data leakage:

| Split | Rows | Fraud Rate (%) | Night Rate (%) | Mean Amount | Median Amount | Purpose |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `transactions_v1.parquet` | 113,922 | 0.21% | 9.36% | 95.10 | 25.00 | Initial baseline training (first 40%) |
| `transactions_v2.parquet` | 113,923 | 0.15% | 9.03% | 86.55 | 21.23 | Data version `v2.0` retraining (next 40%) |
| `transactions_drift_v3.parquet` | 56,962 | 0.13% | 60.00% | 197.27 | 47.50 | Simulated production stream with drift (last 20%) |

### 3. Run Training, Code Quality Checks & Tests
Training reads `data/processed/transactions.parquet`. Build it first (see section 6 for
data versions); MLflow tracking needs the stack from section 5 to be running.

```bash
uv run python scripts/build_dataset.py --parts data/processed/transactions_v1.parquet data/processed/transactions_v2.parquet
uv run python -m src.models.train  # Train the tuned LightGBM config & check the PR-AUC floor
make lint                          # uv run ruff check .
make test                          # uv run pytest -n 4 --dist loadfile (71 tests)
```

### 4. Run Inference API & PostgreSQL with Docker Compose
```bash
docker compose up --build -d
curl http://localhost:8000/health
uv run python scripts/smoke_test_100.py
```

### 5. Experiment Tracking & Model Registry (Week 3)
The stack also runs MinIO (S3 artifact store) and an MLflow Tracking Server:

- MLflow UI: <http://localhost:5000>
- MinIO Console: <http://localhost:9001> (default `minioadmin` / `minioadmin`)

```bash
make up                     # docker compose up --build -d
make experiments            # 5 LightGBM configs logged to MLflow (params, metrics, PR curve, feature importance)
make promote best=1         # best PR-AUC on the newest data version (or v=3 / rollback=1)
docker compose restart api  # the API loads models:/fraudguard-lgbm@production once at startup
curl http://localhost:8000/health   # model_version = fraudguard-lgbm:v<N>@production
```

Promoting archives the previous holder (`@previous-production`, tag `lifecycle=archived`),
so `make promote rollback=1` followed by an API restart restores it.

### 6. Data Versioning & Evaluation Gate (Week 4)

DVC keeps a small pointer (`transactions.parquet.dvc`) in Git and the data itself in the
MinIO bucket `dvc-data`.

| Git tag | Contents | Rows | Frauds |
| :--- | :--- | ---: | ---: |
| `data-v1.0` | `transactions_v1` | 113,922 | 241 |
| `data-v2.0` | `transactions_v1` + `transactions_v2` | 227,845 | 417 |

```bash
make up          # MinIO must be running
make dvc-setup   # once per clone: store the local MinIO keys in .dvc/config.local
make data-pull   # fetch the version the pointer describes
```

The bucket lives on your own machine. On a new machine it is empty, so build the data with
`scripts/build_dataset.py` and upload it with `make data-push`.

Switch data versions without changing the code:

```bash
git checkout data-v1.0 -- data/processed/transactions.parquet.dvc
uv run dvc checkout
# back to the current version
git checkout HEAD -- data/processed/transactions.parquet.dvc
uv run dvc checkout
```

Train, then let the gate decide:

```bash
make train              # logs data_md5, data_rows, train_time_max and moves @staging
make gate               # candidate = @staging; or: make gate v=12
make gate v=12 dry=1    # evaluate only, change nothing
docker compose restart api
```

The gate scores candidate and production on the **same** holdout (the last 30% of the
current data) and promotes only if PR-AUC is strictly higher and p95 latency is at most
50 ms (`evaluation_gate` in `configs/config.yaml`). It refuses a model that may have seen
the holdout or that has no data lineage. The decision is stored as `gate_*` tags on the
candidate version.

`scripts/evaluate_gate.py` exits `0` (promoted or unchanged), `3` (rejected) or `1` (error).
Through `make`, a rejection prints `Error 3` and `make` itself exits `2`, so automation
should call the script directly.

#### Measured results (real data, seed 42)

Stored PR-AUC values from different data versions are **not** comparable: each version has
its own holdout. The v2.0 holdout is harder.

| Model | Trained on | v1.0 holdout | v2.0 holdout | Gate on v2.0 |
| :--- | :--- | ---: | ---: | :--- |
| Baseline (production before Week 4 data) | v1.0 | 0.8163 | 0.7157 | - |
| exp-01 baseline | v2.0 | - | 0.7399 | promoted over 0.7157 |
| exp-02 deeper trees | v2.0 | - | 0.7493 | not run |
| exp-03 higher LR | v2.0 | - | 0.7188 | rejected against 0.7399 |
| exp-04 stronger weight | v2.0 | - | 0.7270 | not run |
| exp-05 conservative reg | v2.0 | - | 0.7708 | promoted over 0.7399 |

* `configs/config.yaml` holds the exp-05 parameters, so a default `make train` reproduces
  0.7708 on v2.0. If production already is exp-05, `make gate` rejects the retrain: a tie is
  not strictly better.
* exp-05 was picked using the same holdout the gate scores on, so 0.7708 is slightly optimistic.
* Latency of `build_features` + `predict_proba` for one row was p95 5-10 ms in these runs.
  It varies with machine load and excludes Pandera validation and the HTTP layer.
* The absolute floor `evaluation.min_pr_auc` is `0.70` (it was `0.80` for v1.0); it only
  blocks broken models.

### 7. Training Pipeline & CI/CD (Week 5)

`pipelines/train_pipeline.py` is a Prefect flow over the same functions as the commands above:

```text
check data version (dvc pull if missing or stale) -> Pandera validation
  -> train, log and register @staging -> evaluation gate -> promote or reject
```

```bash
make up                 # includes the Prefect server, UI on http://localhost:4200
make pipeline           # or: make pipeline dry=1
```

Without `make`, run `uv run python -m pipelines.train_pipeline [--config PATH] [--dry-run]`.
`make pipeline` points at the Prefect server above; the bare command starts a temporary
local one unless `PREFECT_API_URL` is set.

* The gate judges the version that this run registered, not whatever holds `@staging`.
* A rejection (by the gate or the PR-AUC floor) is a normal result: the flow completes and
  exits `0`. Data, training or registry errors fail it.
* A dry run still trains, registers and moves `@staging`; only the gate changes nothing.
* Other flows can call it: `train_pipeline(config_path=..., dry_run=...)` returns a
  `PipelineResult` (status, data MD5, new version, production version, metrics, reasons).

Measured on the v2.0 data with `@production` already at the exp-05 model: the flow registered a
new version with PR-AUC 0.7708, the gate rejected it as a tie (latency p95 11.2 ms) and
`@production` did not move.

`.github/workflows/ci.yml` runs Ruff and pytest on pull requests and on pushes to `main`,
then builds `Dockerfile.serve`. Only pushes to `main` publish the image, as
`ghcr.io/<owner>/<repo>:<commit sha>` and `:latest`. CI cannot reach the local MinIO, so the
tests use synthetic data, a SQLite MLflow and a temporary Prefect server.

---

## Benchmarks

> Updated incrementally as optimization and load-testing stages are completed.

| Metric | Baseline | Optimized | Target | Status |
| :--- | :--- | :--- | :--- | :--- |
| Model Quality (PR-AUC) | **0.8163** *(v1.0 holdout; ROC-AUC: 0.9464, F1: 0.8193)* | **0.7708** *(v2.0 holdout; old production scores 0.7157 there)* | > 0.80 | Met on v1.0 only |
| Serving Docker Image Size | **1.08 GB** (Week 2) / **1.21 GB** (Week 3, with `mlflow-skinny`) | _TBD (Week 6)_ | < 400 MB | Not met (pyarrow, scipy, pandas dominate) |
| Inference p95 Latency (500 VUs) | _TBD (Week 6)_ | _TBD (Week 6)_ | < 30 ms | Pending |
| K8s HPA Autoscaling | 2 Pods | _TBD (Week 6)_ | Auto-scale to 4 Pods at CPU > 70% | Pending |

---

## Implementation Roadmap

- [x] **Stage 0 — Setup & Foundations:** Project scaffolding, `uv` (Python 3.11), `Makefile`, chronological Parquet data pipeline with reproducible drift injection.
- [x] **Week 1 — Validation & Baseline Model:** Pandera schemas, shared stateless feature engineering, LightGBM baseline (`PR-AUC = 0.8163 > 0.80`), 17 `pytest` unit tests.
- [x] **Week 2 — Inference API & Docker:** FastAPI + Pydantic (`/predict`, `/health`), PostgreSQL prediction logging via SQLAlchemy, multi-stage `Dockerfile.serve`, `docker-compose.yml`, 100-request smoke test, and 9 API tests (`26` total).
- [x] **Week 3 — Experiment Tracking & Registry:** MinIO + MLflow Tracking Server, Model Registry (`@staging` → `@production` aliases), 5-run tuning sweep, promotion/rollback CLI, dynamic model loading in FastAPI (`39` tests total).
- [x] **Week 4 — Data Versioning & Evaluation Gate:** DVC remote on MinIO (`v1.0` / `v2.0`), automated Model Evaluation Gate comparing PR-AUC and latency (`64` tests total).
- [x] **Week 5 — Orchestration & CI/CD:** End-to-end Prefect training flow and server, GitHub Actions workflow (`Ruff`, `pytest`, Docker build & push to GHCR; ONNX export arrives in Week 6) (`71` tests total).
- [ ] **Week 6 — ONNX Runtime & Kubernetes:** LightGBM → ONNX conversion, Locust load testing (500 virtual users), local Kubernetes deployment with HPA.
- [ ] **Week 7 — Observability:** Prometheus metrics instrumentation (`p50`/`p95`/`p99`, HTTP errors, fraud prediction rate) and real-time Grafana dashboard.
- [ ] **Week 8 — Drift Detection & Continuous Training:** Evidently AI monitoring flow on PostgreSQL logs with automatic retraining when > 30% key features drift.
