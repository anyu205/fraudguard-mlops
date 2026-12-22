"""Locust load test for POST /predict.

Payloads are generated from a fixed seed, so no data file is needed.

Run headless (500 users): ``make loadtest``, after ``make loadtest-up``.
"""

import os
import random
import sys
from pathlib import Path

from locust import FastHttpUser, between, task

# Locust puts loadtest/ on sys.path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadtest.payloads import make_payloads

# Think time between two requests of one user, in seconds.
WAIT_MIN = float(os.getenv("LOCUST_WAIT_MIN", "1.0"))
WAIT_MAX = float(os.getenv("LOCUST_WAIT_MAX", "2.0"))
PAYLOADS = make_payloads()


class TransactionUser(FastHttpUser):
    """A client that keeps scoring transactions."""

    wait_time = between(WAIT_MIN, WAIT_MAX)

    @task
    def predict(self) -> None:
        self.client.post("/predict", json=random.choice(PAYLOADS))
