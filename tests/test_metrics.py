"""What /metrics exports after real requests."""

import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, multiprocess
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy.orm import Session, sessionmaker

from tests.test_serving import _valid_payload, serving_context  # noqa: F401 - fixture

Samples = dict[tuple[str, tuple[tuple[str, str], ...]], float]


def _scrape(client: TestClient) -> Samples:
    response = client.get("/metrics")
    assert response.status_code == 200
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }


def _value(samples: Samples, name: str, **labels: str) -> float:
    """Sum of the samples of ``name`` that carry all of ``labels``."""
    return sum(
        value
        for (sample_name, sample_labels), value in samples.items()
        if sample_name == name and labels.items() <= dict(sample_labels).items()
    )


def test_predictions_and_errors_are_counted(
    serving_context: tuple[TestClient, sessionmaker[Session]],  # noqa: F811
) -> None:
    client, _ = serving_context
    before = _scrape(client)  # counters are process-wide, so compare differences

    decisions = [client.post("/predict", json=_valid_payload()).json() for _ in range(3)]
    assert client.post("/predict", json={}).status_code == 422
    assert client.get("/nowhere").status_code == 404
    after = _scrape(client)

    def added(name: str, **labels: str) -> float:
        return _value(after, name, **labels) - _value(before, name, **labels)

    frauds = sum(body["is_fraud"] for body in decisions)
    assert added("fraudguard_predictions_total", decision="fraud") == frauds
    assert added("fraudguard_predictions_total", decision="not_fraud") == 3 - frauds
    assert added("fraudguard_fraud_probability_count") == 3
    assert added("http_requests_total", handler="/predict", status="2xx") == 3
    assert added("http_requests_total", handler="/predict", status="4xx") == 1
    assert added("http_requests_total", handler="none", status="4xx") == 1
    assert added("http_request_duration_seconds_count", handler="/predict") == 4
    assert added("http_request_duration_seconds_bucket", handler="/predict", le="0.03") >= 0
    assert _value(after, "fraudguard_model_loaded") == 1
    assert _value(after, "fraudguard_model_info", model_version="v1-test") == 1


def test_probes_and_scrapes_are_not_traffic(
    serving_context: tuple[TestClient, sessionmaker[Session]],  # noqa: F811
) -> None:
    client, _ = serving_context
    for path in ("/health", "/live", "/ready", "/metrics"):
        client.get(path)

    handlers = {
        dict(labels).get("handler")
        for name, labels in _scrape(client)
        if name == "http_requests_total"
    }
    assert not handlers & {"/health", "/live", "/ready", "/metrics"}


def test_workers_sharing_a_directory_are_summed(tmp_path: Path) -> None:
    """Multiprocess mode, as in the image: each process is one uvicorn worker."""
    code = (
        "from src.serving import metrics; "
        "metrics.set_model('m:v1'); metrics.record_prediction(0.9, True)"
    )
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(tmp_path)}
    for _ in range(2):
        subprocess.run([sys.executable, "-c", code], env=env, check=True)

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(tmp_path))

    assert registry.get_sample_value(
        "fraudguard_predictions_total", {"decision": "fraud"}
    ) == 2
    assert registry.get_sample_value("fraudguard_fraud_probability_count") == 2
