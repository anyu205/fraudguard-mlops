"""Idempotently create the S3 buckets FraudGuard needs on MinIO."""

import logging
import os
import sys
import time
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

# Note: boto3/botocore are not in the local venv; they come with the MLflow image.

BUCKETS: tuple[str, ...] = ("mlflow-artifacts", "dvc-data")
NOT_FOUND_CODES = {"404", "NoSuchBucket", "NotFound"}

logger = logging.getLogger("minio-init")


def build_s3_client(endpoint_url: str, access_key: str, secret_key: str) -> Any:
    """Create a boto3 S3 client that talks to MinIO.

    Args:
        endpoint_url: S3 API address, e.g. "http://minio:9000".
        access_key: MinIO root user (AWS access key id).
        secret_key: MinIO root password (AWS secret access key).

    Returns:
        A boto3 S3 client using path-style addressing, short timeouts
        and no internal retries.
    """
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1",
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            connect_timeout=3,
            read_timeout=5,
            retries={"max_attempts": 1, "mode": "standard"},
        ),
    )


def wait_for_s3(client: Any, timeout_s: float = 60.0, interval_s: float = 2.0) -> None:
    """Block until the S3 endpoint answers list_buckets().

    Args:
        client: S3 client from build_s3_client().
        timeout_s: Give up after this many seconds.
        interval_s: Seconds to sleep between attempts.

    Raises:
        TimeoutError: The endpoint never became ready before the deadline.
        ClientError: The server answered with a 4xx error (bad credentials...),
            which waiting cannot fix.
    """
    deadline = time.monotonic() + timeout_s
    attempt = 0
    while True:
        attempt += 1
        try:
            client.list_buckets()
            logger.info("S3 endpoint ready after %d attempt(s)", attempt)
            return
        except ClientError as exc:
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            if status < 500:
                raise  # 4xx: wrong keys / no permission, waiting will not help
            error: Exception = exc
        except BotoCoreError as exc:
            error = exc
        if time.monotonic() >= deadline:
            raise TimeoutError(f"S3 endpoint not ready after {timeout_s:.0f}s: {error}") from error
        logger.info("Waiting for S3 endpoint (attempt %d): %s", attempt, error)
        time.sleep(interval_s)


def ensure_bucket(client: Any, bucket: str) -> bool:
    """Create ``bucket`` if it does not exist yet.

    Args:
        client: S3 client from build_s3_client().
        bucket: Bucket name (lowercase, 3-63 chars, no underscores).

    Returns:
        True if the bucket was created now, False if it already existed.
    """
    try:
        client.head_bucket(Bucket=bucket)
        logger.info("Bucket %s already exists", bucket)
        return False
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in NOT_FOUND_CODES:
            raise

    try:
        client.create_bucket(Bucket=bucket)
    except client.exceptions.BucketAlreadyOwnedByYou:
        return False  # another job just created it: still a success
    logger.info("Created bucket %s", bucket)
    return True


def main() -> int:
    """Read settings from the environment, wait for MinIO, create all buckets.

    Returns:
        Process exit code: 0 on success, 1 on any failure.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    endpoint = os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://minio:9000")
    try:
        client = build_s3_client(
            endpoint,
            os.environ["AWS_ACCESS_KEY_ID"],
            os.environ["AWS_SECRET_ACCESS_KEY"],
        )
        wait_for_s3(client)
        for bucket in BUCKETS:
            ensure_bucket(client, bucket)
    except KeyError as exc:
        logger.error("Missing environment variable: %s", exc)
        return 1
    except (TimeoutError, BotoCoreError, ClientError) as exc:
        logger.error("Bucket bootstrap failed: %s", exc)
        return 1
    logger.info("All buckets ready: %s", ", ".join(BUCKETS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
