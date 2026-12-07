from pathlib import Path

import httpx
import pandas as pd

DATA_PATH = Path("data/processed/transactions_v1.parquet")
API_URL = "http://localhost:8000/predict"
FEATURE_COLS = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]


def main() -> None:
    df = pd.read_parquet(DATA_PATH)[FEATURE_COLS].head(100)
    records = df.to_dict(orient="records")

    with httpx.Client(timeout=10.0) as client:
        for idx, payload in enumerate(records, start=1):
            resp = client.post(API_URL, json=payload)
            resp.raise_for_status()
            if idx % 20 == 0:
                print(f"Sent {idx}/100 requests OK")

    print("Completed 100 requests successfully.")


if __name__ == "__main__":
    main()