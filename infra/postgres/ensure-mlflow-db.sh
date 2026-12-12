#!/bin/sh
# Create the "mlflow" database if it does not exist yet (safe to re-run).
set -eu

psql -v ON_ERROR_STOP=1 -h postgres -U "$POSTGRES_USER" -d "$POSTGRES_DB" <<'SQL'
SELECT 'CREATE DATABASE mlflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow')\gexec
SQL

echo "Database 'mlflow' is ready"
