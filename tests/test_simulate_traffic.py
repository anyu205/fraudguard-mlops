"""The traffic simulator, without a server or the real data."""

from pathlib import Path

import httpx
import pytest

from scripts.simulate_traffic import (
    Payload,
    http_sender,
    load_payloads,
    main,
    parse_args,
    replay,
    schedule,
)
from src.features.core import RAW_COLUMNS
from tests.conftest import make_inference_df


@pytest.fixture
def split(tmp_path: Path) -> Path:
    df = make_inference_df(n_rows=5)
    df["Amount"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    df["Class"] = 1
    path = tmp_path / "split.parquet"
    df.to_parquet(path)
    return path


class FakeClock:
    """Time that only moves when the simulator sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _replay(bodies: list[Payload], send: object, **options: object) -> object:
    clock = FakeClock()
    options.setdefault("rate", 10.0)
    options.setdefault("concurrency", 1)
    return replay(iter(bodies), send, clock=clock, sleep=clock.sleep, **options)


def test_payloads_keep_file_order_and_drop_the_label(split: Path) -> None:
    payloads = load_payloads(split)

    assert [body["Amount"] for body in payloads] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert all(tuple(body) == RAW_COLUMNS for body in payloads)
    assert len(load_payloads(split, rows=2)) == 2


def test_duration_repeats_the_file_and_rows_do_not() -> None:
    bodies = [{"Amount": 1.0}, {"Amount": 2.0}]

    assert list(schedule(bodies, rate=10, duration=None)) == bodies
    assert [b["Amount"] for b in schedule(bodies, rate=10, duration=0.5)] == [1, 2, 1, 2, 1]


def test_replay_sends_in_order_at_the_rate_and_counts_outcomes() -> None:
    bodies = [{"Amount": float(i), "Time": 0.0} for i in range(6)]
    seen: list[Payload] = []

    def send(body: Payload) -> tuple[int, bool]:
        seen.append(body)
        if "Amount" not in body:
            return 422, False
        if body["Amount"] == 4.0:
            raise ConnectionError("refused")
        return 200, body["Amount"] == 1.0

    summary = _replay(bodies, send, invalid_every=3)

    assert [b.get("Amount") for b in seen] == [0, 1, 2, None, 3, 4, 5, None]
    assert (summary.sent, summary.ok, summary.frauds) == (8, 5, 1)
    assert (summary.count(4), summary.count(5), summary.errors) == (2, 0, 1)
    assert summary.seconds == pytest.approx(0.7)  # 8 requests, 0.1 s apart
    assert summary.failed
    assert "flagged as fraud: 1" in summary.report()


@pytest.mark.parametrize(("status", "failed"), [(200, False), (422, True), (503, True)])
def test_a_run_fails_when_nothing_is_scored_or_the_api_errs(status: int, failed: bool) -> None:
    summary = _replay([{"Amount": 1.0}], lambda body: (status, False))

    assert summary.failed is failed


def test_http_sender_reads_the_decision() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/predict"
        return httpx.Response(200, json={"is_fraud": True})

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handle)) as client:
        assert http_sender(client)({"Amount": 1.0}) == (200, True)


def test_defaults_and_missing_file(tmp_path: Path) -> None:
    assert parse_args([]).rows == 1000
    assert parse_args(["--duration", "5"]).rows is None
    with pytest.raises(SystemExit):
        parse_args(["--rate", "0"])
    assert main(["--split", str(tmp_path / "missing.parquet")]) == 1
