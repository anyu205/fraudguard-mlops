"""Locust load test for POST /predict.

Payloads are generated from a fixed seed, so no data file is needed. The shape follows the
dataset: roughly standard-normal V features, a right-skewed Amount and two days of Time.

Run headless (500 users): ``make loadtest``.
"""

import os
import random

from locust import FastHttpUser, between, task

PAYLOAD_COUNT = 1000
# Think time between two requests of one user, in seconds.
WAIT_MIN = float(os.getenv("LOCUST_WAIT_MIN", "1.0"))
WAIT_MAX = float(os.getenv("LOCUST_WAIT_MAX", "2.0"))


def make_payloads(count: int = PAYLOAD_COUNT, seed: int = 42) -> list[dict[str, float]]:
    """Return ``count`` valid /predict request bodies."""
    rng = random.Random(seed)
    return [
        {
            "Time": rng.uniform(0.0, 172_800.0),
            **{f"V{i}": rng.gauss(0.0, 1.5) for i in range(1, 29)},
            "Amount": round(rng.lognormvariate(3.0, 1.5), 2),
        }
        for _ in range(count)
    ]


PAYLOADS = make_payloads()


class TransactionUser(FastHttpUser):
    """A client that keeps scoring transactions."""

    wait_time = between(WAIT_MIN, WAIT_MAX)

    @task
    def predict(self) -> None:
        self.client.post("/predict", json=random.choice(PAYLOADS))
