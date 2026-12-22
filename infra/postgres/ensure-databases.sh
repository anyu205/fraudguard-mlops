#!/bin/sh
# Create the "mlflow" and "prefect" databases if they do not exist yet (safe to re-run).
set -eu

for db in mlflow prefect; do
    psql -v ON_ERROR_STOP=1 -v db="$db" -h postgres -U "$POSTGRES_USER" -d "$POSTGRES_DB" <<'SQL'
SELECT format('CREATE DATABASE %I', :'db')
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = :'db')\gexec
SQL
    echo "Database '$db' is ready"
done
