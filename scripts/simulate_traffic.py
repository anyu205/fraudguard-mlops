"""Replay the rows of a parquet split against POST /predict at a steady rate.

Rows are sent in file order and ``Class`` is never sent. Every accepted row is written to the
prediction log of the API it is sent to, which drift monitoring reads: point ``--url`` at a
throwaway API to try things out.

Usage: ``make simulate``, or
``uv run python scripts/simulate_traffic.py --split data/processed/transactions_v2.parquet``.
"""

import argparse
import itertools
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.core import RAW_COLUMNS

DEFAULT_SPLIT = Path("data/processed/transactions_v2.parquet")
# 127.0.0.1, not localhost: on Windows localhost tries IPv6 first, adding 2 s per connection.
DEFAULT_URL = "http://127.0.0.1:8000"

Payload = dict[str, float]
# Sends one body and returns (HTTP status, is_fraud of a 200 response).
Send = Callable[[Payload], tuple[int, bool]]


@dataclass
class Summary:
    """What a replay did, as seen by the client."""

    statuses: Counter[int] = field(default_factory=Counter)
    frauds: int = 0
    errors: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def sent(self) -> int:
        return sum(self.statuses.values()) + self.errors

    @property
    def ok(self) -> int:
        return self.statuses[200]

    def count(self, hundreds: int) -> int:
        """Responses in one status class, for example ``count(4)`` for 4xx."""
        return sum(n for status, n in self.statuses.items() if status // 100 == hundreds)

    @property
    def failed(self) -> bool:
        """Nothing was scored, or the API or the network failed."""
        return self.ok == 0 or self.errors > 0 or self.count(5) > 0

    def report(self) -> str:
        rate = self.sent / self.seconds if self.seconds else 0.0
        sent = f"sent {self.sent} requests in {self.seconds:.1f} s ({rate:.1f}/s)"
        outcomes = (
            f"200: {self.ok} (flagged as fraud: {self.frauds}), 4xx: {self.count(4)}, "
            f"5xx: {self.count(5)}, connection errors: {self.errors}"
        )
        lines = [sent, outcomes]
        if self.latencies_ms:
            p50, p95 = np.percentile(self.latencies_ms, [50, 95])
            lines.append(f"client latency p50 {p50:.1f} ms, p95 {p95:.1f} ms")
        return "\n".join(lines)


def load_payloads(split: Path, rows: int | None = None) -> list[Payload]:
    """Read request bodies from a parquet split, in file order.

    Args:
        split: File with the columns of ``RAW_COLUMNS``; others, such as ``Class``, are
            not read.
        rows: Read only this many rows from the start.

    Returns:
        One /predict body per row.
    """
    table = pq.read_table(split, columns=list(RAW_COLUMNS))
    if rows is not None:
        table = table.slice(0, rows)
    return table.to_pylist()


def schedule(payloads: list[Payload], rate: float, duration: float | None) -> Iterator[Payload]:
    """The bodies to send: each once, or repeated from the start for ``duration`` seconds."""
    if duration is None:
        return iter(payloads)
    return itertools.islice(itertools.cycle(payloads), round(rate * duration))


def replay(
    bodies: Iterator[Payload],
    send: Send,
    *,
    rate: float,
    concurrency: int = 4,
    invalid_every: int = 0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Summary:
    """Send the bodies in order, starting at most ``rate`` of them per second.

    Args:
        bodies: Request bodies.
        send: Sends one body; an exception counts as a connection error.
        rate: Requests started per second.
        concurrency: Requests in flight at once. A slow API lowers the rate instead of
            building up a queue.
        invalid_every: After every N-th row, also send it without ``Amount``, which the
            API rejects with 422 and does not log. 0 sends none.
        clock: Monotonic time in seconds.
        sleep: Waits the given seconds.

    Returns:
        Counts and latencies of all requests.
    """
    summary = Summary()
    lock = threading.Lock()
    free = threading.Semaphore(concurrency)

    def with_invalid() -> Iterator[Payload]:
        for number, body in enumerate(bodies, start=1):
            yield body
            if invalid_every and number % invalid_every == 0:
                yield {name: value for name, value in body.items() if name != "Amount"}

    def work(body: Payload) -> None:
        began = time.perf_counter()
        try:
            status, is_fraud = send(body)
        except Exception as exc:  # noqa: BLE001 - count it and carry on
            with lock:
                if summary.errors == 0:
                    print(f"request failed: {exc}", file=sys.stderr)
                summary.errors += 1
        else:
            with lock:
                summary.statuses[status] += 1
                summary.frauds += is_fraud
                summary.latencies_ms.append((time.perf_counter() - began) * 1000.0)
        finally:
            free.release()

    start = clock()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for index, body in enumerate(with_invalid()):
            wait = start + index / rate - clock()
            if wait > 0:
                sleep(wait)
            free.acquire()
            pool.submit(work, body)
    summary.seconds = clock() - start
    return summary


def http_sender(client: httpx.Client) -> Send:
    """A ``Send`` that posts to ``/predict`` of the client's base URL."""

    def send(body: Payload) -> tuple[int, bool]:
        response = client.post("/predict", json=body)
        is_fraud = response.status_code == 200 and response.json()["is_fraud"]
        return response.status_code, bool(is_fraud)

    return send


def _positive(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT, help="parquet file")
    parser.add_argument("--url", default=DEFAULT_URL, help="base URL of the API")
    parser.add_argument("--rate", type=_positive, default=20.0, help="requests per second")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--duration", type=_positive, help="seconds (repeats the file)")
    length.add_argument("--rows", type=int, help="first N rows, once (default: 1000)")
    parser.add_argument("--concurrency", type=int, default=4, help="requests in flight")
    parser.add_argument(
        "--invalid-every", type=int, default=0, help="add a bad request after every N rows"
    )
    args = parser.parse_args(argv)
    if args.rows is None and args.duration is None:
        args.rows = 1000
    if (args.rows is not None and args.rows < 1) or args.concurrency < 1:
        parser.error("--rows and --concurrency must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.split.exists():
        print(f"No such file: {args.split}", file=sys.stderr)
        return 1
    # A timed run never needs more rows than it can send.
    rows = args.rows if args.duration is None else max(1, round(args.rate * args.duration))
    payloads = load_payloads(args.split, rows)
    print(f"Replaying {args.split} to {args.url} at {args.rate:g} requests/s")
    with httpx.Client(base_url=args.url, timeout=10.0) as client:
        summary = replay(
            schedule(payloads, args.rate, args.duration),
            http_sender(client),
            rate=args.rate,
            concurrency=args.concurrency,
            invalid_every=args.invalid_every,
        )
    print(summary.report())
    return 1 if summary.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
