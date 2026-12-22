# FraudGuard MLOps

An end-to-end, production-grade **Real-Time Credit Card Fraud Detection** MLOps system designed to run locally at **$0 cloud cost** using Docker Compose and local Kubernetes.

This project demonstrates how to jointly version and automate **Code**, **Data**, and **Models** across the full ML lifecycle: data validation, experiment tracking, model registry, gated promotion, CI/CD, low-latency ONNX serving, autoscaling, observability, and closed-loop drift-triggered retraining.

---

## Architecture Overview

Solid arrows carry **data** (rows, features, model files). Dashed arrows carry **control**
(schedules, triggers, decisions).

```mermaid
flowchart LR
    subgraph DataLayer["Data & Versioning"]
        Raw["creditcard.csv"] --> Prep["prepare_data.py (time split)"]
        Prep --> Parq["v1 / v2 / drift v3"]
        Parq --> DVC["DVC dataset"]
        DVC <--> MinIO[("MinIO")]
    end

    subgraph TrainLayer["Training pipeline (Prefect)"]
        DVC --> Val["Pandera validation"]
        Val --> Train["Shared features + LightGBM + ONNX"]
        Train --> Gate["Evaluation gate (PR-AUC, latency)"]
        Train --> MLflow[("MLflow registry")]
        Gate -. "promote / reject" .-> MLflow
    end

    subgraph ServeLayer["Serving"]
        Client["Transaction stream"] --> API["FastAPI + ONNX Runtime"]
        MLflow -- "@production model" --> API
        API -. "polls the alias" .-> MLflow
        API --> PG[("PostgreSQL prediction_logs")]
        HPA["K8s HPA (CPU > 70%)"] -.-> API
    end

    subgraph ObsLayer["Observability & continuous training"]
        API --> Prom["Prometheus"] --> Graf["Grafana"]
        Sched["Prefect schedule"] -.-> Mon["Monitor flow (Evidently)"]
        PG -- "latest 1,000 rows" --> Mon
        Parq -- "reference v1" --> Mon
        Mon -- "drift: v1 + v2 + new batch" --> DVC
        Mon -. "drift > 30% of key features: retrain" .-> Val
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
│   ├── k8s/                    # kind config and manifests (Deployment, Service, HPA)
│   └── monitoring/             # Prometheus config and Grafana dashboard JSON
├── loadtest/                   # Locust script and synthetic payloads
├── pipelines/                  # Prefect flows: train_pipeline.py and monitor_pipeline.py
├── scripts/
│   ├── prepare_data.py         # Chronological data splitting and controlled drift injection
│   ├── build_dataset.py        # Writes the DVC-tracked dataset from chosen splits
│   ├── simulate_traffic.py     # Replays a parquet split against /predict
│   ├── evaluate_gate.py        # Promotes a candidate only if it beats production
│   ├── export_onnx.py          # Adds the ONNX file to already registered versions
│   ├── promote_model.py        # Manual promotion and rollback
│   └── smoke_test_100.py       # End-to-end 100-request smoke test against /predict
├── src/
│   ├── data_validation/        # Pandera data schemas
│   ├── data_versioning/        # Dataset builder and data version check
│   ├── features/               # Shared feature engineering logic (train & serve)
│   ├── models/                 # LightGBM training, evaluation gate, and ONNX export
│   ├── monitoring/             # Drift check (Evidently)
│   └── serving/                # FastAPI app, model refresh, schemas, PostgreSQL logging
├── tests/                      # Unit and integration tests (pytest)
├── Dockerfile.serve            # Multi-stage serving image (uv + python:3.11-slim, non-root)
├── docker-compose.yml          # Local stack (PostgreSQL, MinIO, MLflow, Prefect, FastAPI, Prometheus, Grafana)
├── docker-compose.loadtest.yml # Separate API and in-memory database for load tests
├── Makefile                    # Standardized developer & ops commands
├── pyproject.toml              # Project metadata and dependencies
└── uv.lock                     # Locked dependency graph for reproducibility
```

---

## Quickstart

### Prerequisites
* Python `3.11` (managed via [`uv`](https://docs.astral.sh/uv/))
* Docker Desktop
* [`kind`](https://kind.sigs.k8s.io/) and `kubectl` (only for section 10)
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
make test                          # uv run pytest -n 4 --dist loadfile (137 tests)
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
# the Compose API picks up the new @production version within about 30 s
curl http://localhost:8000/health   # model_version = fraudguard-lgbm:v<N>@production
```

Promoting archives the previous holder (`@previous-production`, tag `lifecycle=archived`),
so `make promote rollback=1` restores it.

### 6. Data Versioning & Evaluation Gate (Week 4)

DVC keeps a small pointer (`transactions.parquet.dvc`) in Git and the data itself in the
MinIO bucket `dvc-data`.

| Git tag | Contents | Rows | Frauds |
| :--- | :--- | ---: | ---: |
| `data-v1.0` | `transactions_v1` | 113,922 | 241 |
| `data-v2.0` | `transactions_v1` + `transactions_v2` | 227,845 | 417 |
| `data-v3.0` | v1 + v2 + `transactions_drift_v3` shifted by one day | 284,807 | 492 |

The drift split starts before v2 ends, because drift injection moved `Time` within its day.
The builder refuses such an overlap unless the split is named explicitly; it is then moved by
the smallest whole number of days, which keeps every feature the same:

```bash
uv run python scripts/build_dataset.py --parts data/processed/transactions_v1.parquet \
  data/processed/transactions_v2.parquet data/processed/transactions_drift_v3.parquet \
  --shift-by-days data/processed/transactions_drift_v3.parquet
```

The branch keeps the **v2.0** pointer as default: with v3.0 and `train_ratio: 0.7` the whole
drifted batch would be holdout and the v2.0 results below would not reproduce.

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
* Latency of `build_features` + `predict_proba` (LightGBM) for one row was p95 5-10 ms in
  these runs. Since Week 6 the gate times and scores the ONNX file instead (section 8).
* The absolute floor `evaluation.min_pr_auc` is `0.70` (it was `0.80` for v1.0); it only
  blocks broken models.

### 7. Training Pipeline & CI/CD (Week 5)

`pipelines/train_pipeline.py` is a Prefect flow over the same functions as the commands above:

```text
check data version (dvc pull if missing or stale) -> Pandera validation
  -> train, log and register @staging -> export ONNX (parity check)
  -> evaluation gate -> promote or reject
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

### 8. ONNX Serving (Week 6)

The API runs the model with ONNX Runtime and no longer installs LightGBM, pandas, Pandera or
MLflow: it reads the alias, run tags and `onnx/model.onnx` artifact over the MLflow REST API
(so the server must use `--serve-artifacts`, as the Compose one does). The dependencies in
`pyproject.toml` are what the image gets; training packages are in the `train` group, which
`uv sync` installs by default.

* **One feature definition.** `src/features/core.py` (NumPy) is used by serving;
  `build_features` (pandas) wraps the same function, and a test checks they are equal.
* **Request checks** are done by Pydantic alone: all 30 fields, finite, `Time`/`Amount` >= 0,
  no extra fields.
* **Every version needs the ONNX file.** `make train` and `make pipeline` add it. For a
  version registered before Week 6, run `make onnx v=12` (or `v="12 13"`). It only adds a
  file to the version's run. Without it the gate stops with an error and the API starts
  degraded.
* **Local mode** (`MODEL_SOURCE=local`) reads `MODEL_PATH`, now
  `artifacts/baseline_lgbm.onnx`; update an older `.env` that still names the `.joblib`.
* **Model refresh.** With `MODEL_REFRESH_SECONDS` > 0 (30 in Compose, 0 by default) a
  background thread watches the alias, loads and tries out a new version off the request path
  and swaps model, threshold and version as one object. On any failure the old model stays.
  `fraudguard_model_reloads_total{outcome}` counts both. Each worker refreshes on its own.
* Probes: `/live` (process answers) and `/ready` (model loaded); neither queries the database.

**Parity.** ONNX trees compare in float32 and LightGBM in float64, so a value next to a split
threshold can take the other branch. The export fails unless, on the holdout rows, 99.9 % of
probabilities differ by at most `1e-4`, PR-AUC by at most `1e-3` and at most 0.01 % of
decisions change. Measured on 68,354 holdout rows:

| Version | Max abs diff | p99.9 | PR-AUC diff | Changed decisions |
| :--- | ---: | ---: | ---: | ---: |
| v12 / v13 | 8.4e-06 | 1.4e-07 | -2.0e-09 | 0 |
| v7 | 6.6e-04 | 1.2e-07 | -1.0e-08 | 0 |

### 9. Load Test

```bash
make up              # MLflow holds the model
make loadtest-up     # second API on :8001 with an in-memory Postgres (not your data)
make loadtest        # 500 users, 60 s; users=, duration=, host= to change
make loadtest-down
```

Measured conditions: one Windows 11 laptop (22 logical CPUs, Docker Desktop) running Locust
on the host and the API in a container limited to **2 CPUs and 1 GB**, with **2 uvicorn
workers**; 500 users spawned at 100/s, each waiting 1-2 s between requests (about 333
requests/s offered), 60 s measured after spawning. Both images served v12.

| Run (500 users) | Requests/s | p50 | p95 | p99 | Failures | RAM idle / peak |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM + pandas API (before) | 51 | 7,500 ms | 11,000 ms | 12,000 ms | 0 | 502 / 550 MiB |
| ONNX, run 1 | 326 | 10 ms | 160 ms | 330 ms | 0 | 216 / 229 MiB |
| ONNX, run 2 | 313 | 32 ms | 380 ms | 600 ms | 0 | 215 / 232 MiB |
| ONNX, run 3 | 327 | 9 ms | 82 ms | 250 ms | 0 | 216 / 228 MiB |
| ONNX, run 4 | 331 | 8 ms | 34 ms | 130 ms | 0 | - |
| ONNX, 4 CPUs (diagnostic) | 328 | 7 ms | 26 ms | 91 ms | 0 | - |

* **The target of p95 < 30 ms at 500 users is not met on this machine** in the reference
  setup: four runs of the same image gave 34 to 380 ms. The one run under 30 ms had a
  4-CPU limit and is a single diagnostic, not a result to rely on.
* The cause of the spread was not isolated. The machine also runs a
  desktop session, and the 2-CPU container was CPU-throttled in 41 of 737 scheduler periods
  in run 4. Average CPU use there was about one core.
* The old API is saturated (both CPUs busy, 51 requests/s), so its latency is queueing time.
  Forcing LightGBM to one OpenMP thread did not help (36 requests/s).
* Tried: one ONNX Runtime thread per request and a fixed pool of 10 database connections per
  worker (without it, 1,321 Postgres connections were opened for 17,000 requests).
* Use `127.0.0.1`, not `localhost`, on Windows: `localhost` tries IPv6 first and added about
  2 s to each new connection.

### 10. Kubernetes on kind

Needs [`kind`](https://kind.sigs.k8s.io/) and `kubectl`. Measured on a one-node kind v0.33.0
cluster (500 users, 2 minutes, 1 worker per pod, throwaway database):

* The HPA scaled from 2 to 4 pods about 40 s after the load test was launched (CPU at 125 %
  of the request), and all four became ready.
* 30,381 requests, 0 failures, 250-263 req/s; p50 340 ms, p95 960 ms, p99 1,200 ms. Four pods
  still ran at about 99 % of their CPU request, so **p95 < 30 ms is not met here either**.

```bash
make up              # MLflow and MinIO stay in Compose
make k8s-create      # one-node cluster "fraudguard"; NodePort 30080 -> 127.0.0.1:8080
make k8s-load        # build the image and load it into the cluster
make k8s-metrics     # metrics-server with --kubelet-insecure-tls (kind needs it)
make k8s-db          # throwaway Postgres on 127.0.0.1:5433
make k8s-deploy      # Secret, ConfigMap, Deployment (2 pods), Service, HPA
make k8s-loadtest    # 500 users for 5 min; watch with: kubectl get hpa -w
make k8s-status
make k8s-delete
```

* Pods reach Compose through `host.docker.internal`: MLflow on 5000 (listed in its
  `--allowed-hosts`) and Postgres on 5433.
* The database URL is a Secret that `make k8s-deploy` creates from `K8S_DATABASE_URL`; nothing
  secret is committed. It defaults to the throwaway database so load tests cannot pollute
  `prediction_logs`. For the real one (Compose publishes it on `127.0.0.1:5432`), pass `K8S_DATABASE_URL=postgresql+psycopg://<user>:<password>@host.docker.internal:5432/fraudguard`.
* Each pod: 1 worker, requests 500m CPU / 256 Mi, limits 1 CPU / 512 Mi, non-root, read-only
  root filesystem. The HPA keeps 2-4 pods at 70 % of the CPU request.
* The pods load the model once at startup (refresh is not turned on here); a pod that is not
  ready after 150 s is restarted. Restart the deployment after promoting a version.
* A database outage does not restart running pods (liveness uses `/live`), but a pod that
  *starts* during one exits and is retried by Kubernetes.

### 11. Monitoring (Week 7)

`make up` also starts Prometheus and Grafana. Both listen on `127.0.0.1` only.

| Service | URL | Notes |
| :--- | :--- | :--- |
| API metrics | <http://127.0.0.1:8000/metrics> | Scraped every 5 s |
| Prometheus | <http://127.0.0.1:9090> | Alert rules on `/alerts` |
| Grafana | <http://127.0.0.1:3000> | Dashboard "FraudGuard API" is the home page; default `admin` / `admin` |

Set `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` before the first start to change the login
(Grafana keeps it in its volume afterwards).

* **Metrics.** `http_requests_total` (by handler and status class) and
  `http_request_duration_seconds` (buckets dense around 30 ms) come from
  `prometheus-fastapi-instrumentator`; `/health`, `/live`, `/ready` and `/metrics` are not
  counted. The API adds `fraudguard_predictions_total{decision}`,
  `fraudguard_fraud_probability`, `fraudguard_model_loaded` and `fraudguard_model_info`.
* **Several workers.** In the image, uvicorn workers share their values through files in
  `/tmp/prometheus`, emptied at every start, so one scrape returns the totals of the container.
  Counters start at zero again when the container restarts.
* **Alerts** (`infra/monitoring/alerts.yml`): API down, no model loaded, more than 1 % 5xx,
  p95 of `/predict` above 30 ms. They are only shown in Prometheus: there is no Alertmanager.
* The Kubernetes pods expose `/metrics`, but nothing scrapes them yet.
* After editing the dashboard JSON, run `docker compose restart grafana`.

```bash
make simulate                                  # first 1,000 rows of transactions_v2, 20 req/s
make simulate duration=60 rate=40              # for 60 s
make simulate split=data/processed/transactions_drift_v3.parquet url=http://127.0.0.1:8001
```

Without `make`: `uv run python scripts/simulate_traffic.py --help`. Rows are sent in file
order without `Class`; `--invalid-every N` adds requests the API rejects, to show 4xx.
**Every accepted row is written to the target's `prediction_logs`**, which drift monitoring
reads. To try things without touching it, run `make loadtest-up` and use port 8001 (Prometheus
scrapes only the API on port 8000).

Measured on the laptop of section 9, against the load-test API (2 workers, 2 CPUs, read-only
root filesystem, Prometheus temporarily pointed at it), 90 s at 40 req/s from
`transactions_v2` with `--invalid-every 40`:

* 3,690 requests: 3,600 scored, 90 rejected with 422, no 5xx.
* Prometheus, the simulator and the database agree: 3,600 predictions, 3 flagged as fraud.
* Every dashboard panel returned data; `/predict` in the API: p50 about 3.5 ms, p95 about
  5 ms, p99 about 6 ms. This is a light load, not the 500-user test of section 9.

### 12. Drift Monitoring & Continuous Training (Week 8)

```bash
make monitor                  # one check now
make monitor-serve            # a check every 120 s (interval=, config=); Ctrl+C to stop
make simulate-drift           # replay the first 1,000 rows of the drift split
```

The monitor runs on the host (it needs the data, DVC and git files of the clone) and reads
Postgres on `127.0.0.1:5432` with a read-only query. Settings are the `drift` section of
`configs/config.yaml`.

```text
latest 1,000 predictions (fewer: "not enough data")
  -> Evidently: key features against reference v1 -> HTML report in artifacts/drift_reports/
  -> drift share <= 30%: done
  -> else build v3.0 (v1 + v2 + shifted drift batch)
       already used for a retraining (MLflow run with this data MD5 and train_ratio): done
       else dvc add + dvc push -> train_pipeline with train_ratio 0.9 -> gate
```

* **Key features (14)**, fixed before any run: the 10 with the highest gain in the production
  model plus `Amount` and the columns derived from `Amount` and `Time`.
* **Thresholds.** The score is the normed Wasserstein distance. A window of 1,000 consecutive
  rows covers minutes and v1 covers 20 hours, so with Evidently's fixed 0.1 *every* normal
  window is "drifted". Each feature's threshold is instead the 95th percentile of the
  distances of v1's own 1,000-row windows (at least 0.1). Only v1 is used for this.
* **Labels** of the new batch come from the parquet file. In reality they arrive days or weeks
  late, and the retraining would have to wait for them.
* The retraining rewrites `data/processed/transactions.parquet` and its `.dvc` pointer and
  does not commit. Return to v2.0 with `git checkout HEAD -- data/processed/transactions.parquet.dvc && uv run dvc checkout`.
* With `train_ratio: 0.9` about half of the new batch is trained on and the rest is the
  holdout, for the candidate and production alike. It has only 34 frauds, so **PR-AUC on it
  is noisy**.

#### How well the check detects (measured, consecutive 1,000-row windows)

| Threshold | v1 (reference itself) | v2 (normal traffic) | drift v3 |
| :--- | ---: | ---: | ---: |
| fixed 0.1 | 113 / 113 | 113 / 113 | 56 / 56 |
| **95th percentile (used)** | 8 / 113 | **14 / 113** | **17 / 56** |
| 99th percentile | 0 / 113 | 1 / 113 | 0 / 56 |

Numbers are windows above the 30% limit. **This is a weak detector.** It raises a false alarm
on 12% of normal windows and catches only 30% of drifted ones. The demo works because the
first 1,000 drift rows score 36% (`V4`, `V3`, `Amount`, `amount_log`, `hour_cos`); two of
those five (`V4`, `V3`) were not touched by the drift injection. The first 1,000 rows of v2
score 0%. Time-of-day changes are almost invisible in such a short window (`is_night` cannot
exceed its threshold at all). A longer window, or a reference matched on time of day, would be
the next thing to try.

### 13. Closed-Loop Demo

This is also the script for a 2-3 minute screen recording.

1. `make up`, then open Grafana (<http://127.0.0.1:3000>), Prefect
   (<http://127.0.0.1:4200>) and MLflow (<http://127.0.0.1:5000>).
2. `curl http://127.0.0.1:8000/health` shows the version served.
3. In a second terminal: `make monitor-serve`.
4. Normal traffic: `make simulate`. The next monitor run reports no drift (0% on these rows).
5. Drift: `make simulate-drift` (50 s). The next scheduled run reports 36%, builds v3.0 and
   starts `fraudguard-train` as a subflow.
6. Prefect shows the flow and the `drift-report` artifact; MLflow shows the new version with
   its `gate_*` tags.
7. The gate decides. Promoted: `/health` shows the new version within about 30 s, without a
   restart. Rejected: `@production` stays.
8. The run after that reports drift and does nothing: this data has been used.

**What happened in the measured run** (2026-12-22, this stack, 20 req/s):

| Time | Event |
| :--- | :--- |
| 18:28:31 | scheduled run: not enough data (400 predictions) |
| 18:28:36 - 18:29:27 | 1,000 drift rows replayed, all 200 |
| 18:30:26 | scheduled run starts |
| 18:30:35 | drift share 36% |
| 18:30:46 | v3.0 pushed, training starts |
| 18:31:11 | gate **rejects** v15: PR-AUC 0.7568 vs production (v12) 0.7701; latency passes |
| 18:32:41 | next run: drift, data already used, no retraining |

The whole run took 46 s. `@production` stayed v12 and `@staging` moved from v14 to v15. A
rejection is a valid outcome: the train ratio was fixed beforehand and nothing was tuned
against this holdout. A promotion followed by the API switching versions was therefore
**not** observed on this stack; the switch was checked with a throwaway registry and in tests.

The guard remembers per MLflow experiment, so running the demo again on the same registry
ends at step 5 with "already used". To retrain once more without deleting anything, copy
`configs/config.yaml`, change `mlflow.experiment_name`, and use
`make monitor-serve config=<copy>`.

### 14. Reproduce from a Clean Clone

Needs Docker Desktop, `uv`, GNU Make and Kaggle's `creditcard.csv` in `data/raw/`.

```bash
# 1. environment and data
uv sync --frozen
uv run python scripts/prepare_data.py
uv run python scripts/build_dataset.py --parts data/processed/transactions_v1.parquet data/processed/transactions_v2.parquet
# 2. stack, DVC remote and first production model
make up && make dvc-setup && make data-push && make pipeline
# 3. closed loop (two terminals)
make monitor-serve
make simulate-drift
```

The API starts without a model and loads it within 30 s of the first promotion. These steps
were not run from an empty machine; the same sequence was rehearsed on a second clone with a
throwaway registry and database (the v2.0 build reproduced the committed MD5).

### Known Limits

* The drift check is weak (table above), and its report is per window: no trend over runs.
* The retraining learns from the configured batch file, not from the logged rows.
* A retraining that fails before MLflow logs a run is retried at every interval; one that
  fails after it (export, gate) is not retried until the data changes.
* Nothing stops `make monitor` from overlapping a scheduled run.
* The scheduler is a host process, not a Compose service; stopping it by force leaves its
  Prefect schedule active with late runs.
* Evidently 0.7.23 does not import under pandas 3; `src/monitoring/drift.py` supplies the one
  missing name, used only by a legacy check that is not called.
* The p95 < 30 ms target under 500 users is still not met (section 9).

---

## Benchmarks

> Updated incrementally as optimization and load-testing stages are completed.

| Metric | Baseline | Optimized | Target | Status |
| :--- | :--- | :--- | :--- | :--- |
| Model Quality (PR-AUC) | **0.8163** *(v1.0 holdout; ROC-AUC: 0.9464, F1: 0.8193)* | **0.7708** *(v2.0 holdout; old production scores 0.7157 there)* | > 0.80 | Met on v1.0 only |
| Serving Docker Image Size | **1.08 GB** (Week 2) / **1.21 GB** (Week 3, with `mlflow-skinny`) | **398 MB** (99 MB compressed content) | < 400 MB | Met (2 MB to spare) |
| Inference p95 Latency (500 VUs) | **11,000 ms** (51 req/s) | **34-380 ms** (313-331 req/s), see section 9 | < 30 ms | Not met |
| API RAM under load (2 workers) | **550 MiB** | **228-232 MiB** | - | - |
| Drift detected: normal / drifted windows (>30% rule) | **100% / 100%** (fixed threshold 0.1) | **12% / 30%** (calibrated) | - | Weak, see section 12 |
| Drift run: check, retrain, gate | - | **46 s** | no manual step | Met (gate rejected) |
| K8s HPA Autoscaling | 2 Pods | **2 → 4 Pods** under 500 users | Auto-scale to 4 Pods at CPU > 70% | Met |

---

## Implementation Roadmap

- [x] **Stage 0 — Setup & Foundations:** Project scaffolding, `uv` (Python 3.11), `Makefile`, chronological Parquet data pipeline with reproducible drift injection.
- [x] **Week 1 — Validation & Baseline Model:** Pandera schemas, shared stateless feature engineering, LightGBM baseline (`PR-AUC = 0.8163 > 0.80`), 17 `pytest` unit tests.
- [x] **Week 2 — Inference API & Docker:** FastAPI + Pydantic (`/predict`, `/health`), PostgreSQL prediction logging via SQLAlchemy, multi-stage `Dockerfile.serve`, `docker-compose.yml`, 100-request smoke test, and 9 API tests (`26` total).
- [x] **Week 3 — Experiment Tracking & Registry:** MinIO + MLflow Tracking Server, Model Registry (`@staging` → `@production` aliases), 5-run tuning sweep, promotion/rollback CLI, dynamic model loading in FastAPI (`39` tests total).
- [x] **Week 4 — Data Versioning & Evaluation Gate:** DVC remote on MinIO (`v1.0` / `v2.0`), automated Model Evaluation Gate comparing PR-AUC and latency (`64` tests total).
- [x] **Week 5 — Orchestration & CI/CD:** End-to-end Prefect training flow and server, GitHub Actions workflow (`Ruff`, `pytest`, Docker build & push to GHCR; ONNX export arrives in Week 6) (`71` tests total).
- [x] **Week 6 — ONNX Runtime & Kubernetes:** LightGBM → ONNX conversion, Locust load testing (500 virtual users), local Kubernetes deployment with HPA. 398 MB image, HPA verified on kind (2 → 4 pods); the p95 < 30 ms target is not met (`101` tests total).
- [x] **Week 7 — Observability:** Prometheus metrics (`p50`/`p95`/`p99`, HTTP errors, fraud prediction rate), alert rules, provisioned Grafana dashboard and a traffic simulator (`116` tests total).
- [x] **Week 8 — Drift Detection & Continuous Training:** Evidently monitoring flow on the PostgreSQL logs, automatic retraining and gate when > 30% of key features drift, and model refresh in the API (`137` tests total).
