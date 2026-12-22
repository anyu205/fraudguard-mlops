"""Synthetic /predict request bodies.

Kept apart from the locustfile: importing Locust patches the whole process (gevent).
"""

import random

PAYLOAD_COUNT = 1000


def make_payloads(count: int = PAYLOAD_COUNT, seed: int = 42) -> list[dict[str, float]]:
    """Return ``count`` valid request bodies, the same ones for the same seed.

    The shape follows the dataset: roughly standard-normal V features, a right-skewed
    Amount and two days of Time.
    """
    rng = random.Random(seed)
    return [
        {
            "Time": rng.uniform(0.0, 172_800.0),
            **{f"V{i}": rng.gauss(0.0, 1.5) for i in range(1, 29)},
            "Amount": round(rng.lognormvariate(3.0, 1.5), 2),
        }
        for _ in range(count)
    ]
