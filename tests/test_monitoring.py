"""Offline checks of the Prometheus and Grafana files (no Docker needed)."""

import json
import re
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy.orm import Session, sessionmaker

from tests.test_serving import _valid_payload, serving_context  # noqa: F401 - fixture

ROOT = Path(__file__).resolve().parents[1]
MONITORING = ROOT / "infra" / "monitoring"
DASHBOARD = MONITORING / "grafana" / "dashboards" / "fraudguard.json"
METRIC_NAME = re.compile(r"\b(?:http|fraudguard)_[a-z0-9_]+\b")


def load(path: str) -> dict[str, Any]:
    return yaml.safe_load((MONITORING / path).read_text(encoding="utf-8"))


def dashboard() -> dict[str, Any]:
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


def queries() -> list[str]:
    panels = [t["expr"] for panel in dashboard()["panels"] for t in panel["targets"]]
    alerts = [rule["expr"] for group in load("alerts.yml")["groups"] for rule in group["rules"]]
    return panels + alerts


def test_every_queried_metric_is_exported(
    serving_context: tuple[TestClient, sessionmaker[Session]],  # noqa: F811
) -> None:
    client, _ = serving_context
    client.post("/predict", json=_valid_payload())
    exported = {
        sample.name
        for family in text_string_to_metric_families(client.get("/metrics").text)
        for sample in family.samples
    }

    used = {name for expr in queries() for name in METRIC_NAME.findall(expr)}

    assert used, "no metric found in the queries"
    assert used <= exported, used - exported


def test_prometheus_scrapes_the_compose_api_every_five_seconds() -> None:
    config = load("prometheus.yml")
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}

    assert config["global"]["scrape_interval"] == "5s"
    assert config["rule_files"] == ["alerts.yml"]
    assert jobs["fraudguard-api"]["static_configs"][0]["targets"] == ["api:8000"]
    job_labels = re.findall(r'job="([^"]+)"', " ".join(queries()))
    assert set(job_labels) == set(jobs)


def test_alerts_cover_the_four_failures() -> None:
    rules = [rule for group in load("alerts.yml")["groups"] for rule in group["rules"]]

    assert {rule["alert"] for rule in rules} == {
        "ApiDown",
        "NoModelLoaded",
        "HighServerErrorRate",
        "PredictLatencyAboveTarget",
    }
    assert all(rule["annotations"]["summary"] for rule in rules)


def test_grafana_provisioning_matches_dashboard_and_compose() -> None:
    source = load("grafana/provisioning/datasources/prometheus.yml")["datasources"][0]
    provider = load("grafana/provisioning/dashboards/dashboards.yml")["providers"][0]
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))[
        "services"
    ]
    panels = dashboard()["panels"]

    assert {panel["datasource"]["uid"] for panel in panels} == {source["uid"]}
    assert len({panel["id"] for panel in panels}) == len(panels)
    assert any(
        volume.split(":")[1] == provider["options"]["path"]
        for volume in services["grafana"]["volumes"]
    )
    for name in ("prometheus", "grafana"):
        assert not services[name]["image"].endswith(":latest")
        assert all(port.startswith("127.0.0.1:") for port in services[name]["ports"])
        assert "healthcheck" in services[name]
