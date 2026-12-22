"""Prometheus metrics of the serving API, exposed on ``/metrics``.

The image runs one or more uvicorn workers. When ``PROMETHEUS_MULTIPROC_DIR`` is set (see
``Dockerfile.serve``), every worker writes its values to files there and any worker answers a
scrape with the sum over all of them. Without it, values live in process memory.
"""

import os

from fastapi import FastAPI
from prometheus_client import Counter, Gauge, Histogram, multiprocess
from prometheus_fastapi_instrumentator import Instrumentator

# Probes and the scrape itself are not traffic.
EXCLUDED_HANDLERS = [r"^/metrics$", r"^/health$", r"^/live$", r"^/ready$"]
# Seconds. Dense around the 30 ms p95 target, so p50/p95/p99 can be told apart there.
LATENCY_BUCKETS = (
    0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035,
    0.04, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
)  # fmt: skip
PROBABILITY_BUCKETS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)

PREDICTIONS = Counter(
    "fraudguard_predictions_total", "Predictions served, by decision.", ["decision"]
)
# Both series exist from the start, so rates and ratios read 0 rather than "no data".
for _decision in ("fraud", "not_fraud"):
    PREDICTIONS.labels(_decision)

FRAUD_PROBABILITY = Histogram(
    "fraudguard_fraud_probability",
    "Fraud probability of each prediction.",
    buckets=PROBABILITY_BUCKETS,
)
# "live" modes ignore workers that have exited; min: every worker must have a model.
MODEL_LOADED = Gauge(
    "fraudguard_model_loaded",
    "1 if the model is loaded, else 0.",
    multiprocess_mode="livemin",
)
MODEL_INFO = Gauge(
    "fraudguard_model_info",
    "Always 1; the label names the model being served.",
    ["model_version"],
    multiprocess_mode="livemax",
)
MODEL_RELOADS = Counter(
    "fraudguard_model_reloads_total",
    "Attempts to switch to a new model version while serving, by outcome.",
    ["outcome"],
)
for _outcome in ("success", "failure"):
    MODEL_RELOADS.labels(_outcome)
_served: str | None = None


def instrument(app: FastAPI) -> None:
    """Count and time the HTTP requests of ``app`` and add ``GET /metrics``."""
    Instrumentator(excluded_handlers=EXCLUDED_HANDLERS).instrument(
        app, latency_lowr_buckets=LATENCY_BUCKETS
    ).expose(app, include_in_schema=False)


def set_model(model_version: str | None) -> None:
    """Publish which model this process serves; None means no model is loaded."""
    global _served
    MODEL_LOADED.set(0 if model_version is None else 1)
    # With several workers, values live in files that clear() does not empty: the previous
    # series has to be set to 0, or it would still read as served.
    if _served is not None and _served != model_version:
        MODEL_INFO.labels(_served).set(0)
    MODEL_INFO.clear()
    _served = model_version
    if model_version is not None:
        MODEL_INFO.labels(model_version).set(1)


def record_prediction(probability: float, is_fraud: bool) -> None:
    """Count one prediction that was returned to a client."""
    PREDICTIONS.labels("fraud" if is_fraud else "not_fraud").inc()
    FRAUD_PROBABILITY.observe(probability)


def record_reload(success: bool) -> None:
    """Count one attempt to switch to another model version."""
    MODEL_RELOADS.labels("success" if success else "failure").inc()


def mark_process_stopped() -> None:
    """Drop this worker's live gauges when it shuts down (multiprocess mode only)."""
    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        multiprocess.mark_process_dead(os.getpid())
