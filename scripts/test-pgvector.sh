#!/usr/bin/env bash
# Runs the backend-agnostic tests plus the pgvector-backed contract, against
# either an explicitly supplied disposable database or a disposable container.
#
# An externally supplied HYPATIA_TEST_POSTGRES_URL is never used by default:
# these tests DROP SCHEMA CASCADE and one even CREATE/DROPs a database and role.
# Reusing one requires BOTH safety gates:
#   1) the database name looks like a test database (contains "test" or
#      "probe", case-insensitive), and
#   2) HYPATIA_TEST_POSTGRES_ASSUME_DISPOSABLE=1 was set explicitly.
# If the URL is reachable but a gate is missing the script falls back to the
# disposable container. If no URL is configured or it is unreachable, the
# script skips cleanly (exit 0) instead of failing.
set -euo pipefail
cd "$(dirname "$0")/.."

use_external=false
if [ -z "${HYPATIA_TEST_POSTGRES_URL:-}" ]; then
    printf 'SKIP: HYPATIA_TEST_POSTGRES_URL is not set; no PostgreSQL test target configured.\n'
    exit 0
fi

url_reachable() {
    local url="$1"
    if command -v psql >/dev/null 2>&1; then
        PGCONNECT_TIMEOUT=5 psql -w "$url" -Atqc 'SELECT 1' >/dev/null 2>&1
    elif command -v pg_isready >/dev/null 2>&1; then
        pg_isready -q -t 5 -d "$url" >/dev/null 2>&1
    else
        return 1
    fi
}

# Extract the database name from a postgres:// URL: the path segment after the
# host (before any ?query or #fragment). A URL with no path has no database
# name and fails the whitelist below.
url_db_name() {
    local url="$1"
    local without_query="${url%%\?*}"
    without_query="${without_query%%#*}"
    case "$without_query" in
        *://*/*) printf '%s\n' "${without_query##*/}" ;;
        *) printf '\n' ;;
    esac
}

if ! url_reachable "$HYPATIA_TEST_POSTGRES_URL"; then
    printf 'SKIP: HYPATIA_TEST_POSTGRES_URL is set but not reachable; no PostgreSQL test target available.\n'
    exit 0
fi

db_name="$(url_db_name "$HYPATIA_TEST_POSTGRES_URL")"
db_name_lower="$(printf '%s' "$db_name" | tr '[:upper:]' '[:lower:]')"
db_is_test=false
case "$db_name_lower" in
    *test*|*probe*) db_is_test=true ;;
esac

if [ "$db_is_test" = true ] && [ "${HYPATIA_TEST_POSTGRES_ASSUME_DISPOSABLE:-}" = "1" ]; then
    use_external=true
    printf 'Using external disposable PostgreSQL database %s (HYPATIA_TEST_POSTGRES_ASSUME_DISPOSABLE=1)\n' "$db_name"
    if command -v psql >/dev/null 2>&1; then
        PGCONNECT_TIMEOUT=5 psql -w "$HYPATIA_TEST_POSTGRES_URL" -v ON_ERROR_STOP=1 -Atqc \
            "CREATE EXTENSION IF NOT EXISTS vector; SELECT version(); SELECT extversion FROM pg_extension WHERE extname = 'vector';"
    fi
else
    if [ "$db_is_test" != true ]; then
        printf 'Refusing external HYPATIA_TEST_POSTGRES_URL: database name "%s" is not a test/probe database; using a disposable container instead.\n' "$db_name" >&2
    else
        printf 'Refusing external HYPATIA_TEST_POSTGRES_URL: set HYPATIA_TEST_POSTGRES_ASSUME_DISPOSABLE=1 to confirm it is disposable; using a disposable container instead.\n' >&2
    fi
fi

container="hypatia-pgvector-test-$$"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }

if [ "$use_external" != true ]; then
    image="${HYPATIA_PGVECTOR_TEST_IMAGE:-pgvector/pgvector:pg17-trixie}"
    trap cleanup EXIT
    image_id="$(docker image inspect "$image" --format '{{.Id}}')"
    printf 'Testing image %s (%s)\n' "$image" "$image_id"
    docker run -d --name "$container" -e POSTGRES_PASSWORD=hypatia-test-only -e POSTGRES_DB=hypatia_test -p 127.0.0.1:0:5432 "$image_id" >/dev/null
    ready=false
    for attempt in $(seq 1 30); do
        if docker exec "$container" pg_isready -h 127.0.0.1 -U postgres -d hypatia_test >/dev/null 2>&1; then ready=true; break; fi
        sleep 1
    done
    if [ "$ready" != true ]; then docker logs "$container"; exit 1; fi
    port="$(docker port "$container" 5432/tcp | awk -F: '{print $NF}')"
    docker exec "$container" psql -v ON_ERROR_STOP=1 -U postgres -d hypatia_test -c "CREATE EXTENSION vector; SELECT version(); SELECT extversion FROM pg_extension WHERE extname = 'vector';"
    export HYPATIA_TEST_POSTGRES_URL="postgres://postgres:hypatia-test-only@127.0.0.1:$port/hypatia_test?sslmode=disable"
fi

cargo test --locked --lib --test backend_contract
cargo test --locked --features postgres-backend --lib --test backend_contract --test postgres_store -- --include-ignored
