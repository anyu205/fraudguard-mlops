"""The REST client serving uses against a tracking server, with a stub server."""

import json
import threading
import urllib.error
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from src.serving.registry import fetch_model


class StubTrackingServer(BaseHTTPRequestHandler):
    artifact_uri = "mlflow-artifacts:/1/abc/artifacts"

    def do_GET(self) -> None:
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/api/2.0/mlflow/registered-models/alias" and query["alias"] == [
            "production"
        ]:
            self._reply({"model_version": {"version": "12", "run_id": "abc"}})
        elif url.path == "/api/2.0/mlflow/runs/get" and query["run_id"] == ["abc"]:
            self._reply(
                {
                    "run": {
                        "info": {"artifact_uri": self.artifact_uri},
                        "data": {"tags": [{"key": "decision_threshold", "value": "0.4"}]},
                    }
                }
            )
        elif url.path == "/api/2.0/mlflow-artifacts/artifacts/1/abc/artifacts/onnx/model.onnx":
            self._send(b"onnx-bytes")
        else:
            self.send_error(404)

    def _reply(self, body: dict) -> None:
        self._send(json.dumps(body).encode())

    def _send(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def tracking_uri() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubTrackingServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_model_downloads_the_onnx_file_of_the_alias(tracking_uri: str) -> None:
    found = fetch_model(tracking_uri, "fraudguard-lgbm", "production")

    assert found.version == "12"
    assert found.run_tags == {"decision_threshold": "0.4"}
    assert found.model_bytes == b"onnx-bytes"


def test_fetch_model_fails_on_a_missing_alias(tracking_uri: str) -> None:
    with pytest.raises(urllib.error.HTTPError):
        fetch_model(tracking_uri, "fraudguard-lgbm", "staging")


def test_fetch_model_needs_a_proxying_server(
    tracking_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(StubTrackingServer, "artifact_uri", "s3://bucket/1/abc/artifacts")

    with pytest.raises(ValueError, match="--serve-artifacts"):
        fetch_model(tracking_uri, "fraudguard-lgbm", "production")
