"""Offline checks of the Kubernetes manifests (no cluster needed)."""

from pathlib import Path
from typing import Any

import yaml

from src.serving.app import app
from src.serving.config import Settings

K8S = Path(__file__).resolve().parents[1] / "infra" / "k8s"


def load(name: str) -> dict[str, Any]:
    return yaml.safe_load((K8S / name).read_text(encoding="utf-8"))


def container() -> dict[str, Any]:
    return load("deployment.yaml")["spec"]["template"]["spec"]["containers"][0]


def test_kustomization_lists_existing_manifests_and_no_secret() -> None:
    resources = load("kustomization.yaml")["resources"]

    assert sorted(resources) == [
        "configmap.yaml",
        "deployment.yaml",
        "hpa.yaml",
        "service.yaml",
    ]
    assert all(load(name)["kind"] != "Secret" for name in resources)
    assert "DATABASE_URL" not in load("configmap.yaml")["data"]


def test_deployment_runs_two_limited_non_root_replicas() -> None:
    spec = load("deployment.yaml")["spec"]
    pod = spec["template"]["spec"]

    assert spec["replicas"] == 2
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["runAsUser"] != 0
    assert container()["securityContext"]["allowPrivilegeEscalation"] is False
    for kind in ("requests", "limits"):
        assert set(container()["resources"][kind]) == {"cpu", "memory"}


def test_probes_use_endpoints_that_exist_and_liveness_ignores_the_database() -> None:
    routes = {route.path for route in app.routes}
    paths = {
        probe: container()[probe]["httpGet"]["path"]
        for probe in ("startupProbe", "readinessProbe", "livenessProbe")
    }

    assert set(paths.values()) <= routes
    assert paths == {
        "startupProbe": "/ready",  # ready = model loaded
        "readinessProbe": "/ready",
        "livenessProbe": "/live",  # never /health, which queries the database
    }


def test_service_and_cluster_agree_on_ports_and_labels() -> None:
    service = load("service.yaml")["spec"]
    labels = load("deployment.yaml")["spec"]["template"]["metadata"]["labels"]
    mapping = load("kind-cluster.yaml")["nodes"][0]["extraPortMappings"][0]

    assert service["selector"].items() <= labels.items()
    assert service["ports"][0]["targetPort"] == container()["ports"][0]["name"]
    assert service["ports"][0]["nodePort"] == mapping["containerPort"]


def test_hpa_scales_two_to_four_at_seventy_percent_cpu() -> None:
    hpa = load("hpa.yaml")

    assert hpa["apiVersion"] == "autoscaling/v2"
    assert hpa["spec"]["scaleTargetRef"]["name"] == load("deployment.yaml")["metadata"]["name"]
    assert (hpa["spec"]["minReplicas"], hpa["spec"]["maxReplicas"]) == (2, 4)
    assert hpa["spec"]["metrics"][0]["resource"] == {
        "name": "cpu",
        "target": {"type": "Utilization", "averageUtilization": 70},
    }


def test_configmap_keys_are_settings_and_mlflow_admits_the_pods() -> None:
    data = load("configmap.yaml")["data"]
    compose = (K8S.parents[1] / "docker-compose.yml").read_text(encoding="utf-8")

    unknown = {key.lower() for key in data} - set(Settings.model_fields)
    assert unknown == {"web_concurrency"}  # read by uvicorn
    assert "host.docker.internal:*" in compose
