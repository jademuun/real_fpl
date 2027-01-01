#!/usr/bin/env bash
# Prepare the `fpl` database to be streamed to Kafka by Debezium (streaming/player_snapshots.json;
# see "Streaming to Kafka" in README.md).
#
#   scripts/setup-stream.sh
#
# What it makes:
#   * a login user fpl_debezium that may replicate and may read player_snapshots, nothing else,
#     so that the password kept on Kafka Connect's side can't change any data. Users belong to
#     the whole instance, not one database, hence the project's prefix;
#   * a publication fpl_kafka: Postgres's list of what a replication reader is sent. Made here
#     because fpl_debezium may not create one.
# Safe to re-run: what exists is kept, and the password and grants are set again. It must be
# re-run after a database is restored (the dump doesn't hold the grant to connect).
#
# As in create-db.sh, the password is asked for and never taken as an argument (arguments show up
# in `ps` and in shell history), and it runs as the admin user inside the container.
set -euo pipefail

container="${REAL_FPL_PG_CONTAINER:-postgres}"

admin_psql() { docker exec -i "$container" psql -U postgres -v ON_ERROR_STOP=1 -q "$@"; }

# Without logical WAL the script would succeed and the connector fail later, so stop here.
# </dev/null: `docker exec -i` would otherwise swallow the password waiting on stdin.
level="$(admin_psql -Atc 'SHOW wal_level' </dev/null)"
if [[ "$level" != logical ]]; then
    echo "wal_level is '$level', not 'logical': restart Postgres with this repo's compose.yaml first" >&2
    exit 1
fi

read -r -s -p "password for user 'fpl_debezium': " pw; echo >&2
read -r -s -p "again: " pw2; echo >&2
[[ -n "$pw" && "$pw" == "$pw2" ]] || { echo "passwords empty or different" >&2; exit 2; }
# The same password goes into moflik's .env, where quotes, $ or # would be read differently.
# Letters and digits mean the same in both places (LC_ALL=C: no accented letters either).
LC_ALL=C
[[ "$pw" =~ ^[A-Za-z0-9]+$ ]] || { echo "use letters and digits only" >&2; exit 2; }

# On stdin, not on the command line, so the password never appears in `ps`.
# \gexec runs the text a SELECT returns: "create only if missing".
admin_psql -d fpl <<SQL
SELECT 'CREATE ROLE fpl_debezium' WHERE NOT EXISTS
    (SELECT FROM pg_roles WHERE rolname = 'fpl_debezium') \gexec
ALTER ROLE fpl_debezium WITH LOGIN REPLICATION NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD '$pw';
GRANT CONNECT ON DATABASE fpl TO fpl_debezium;
GRANT SELECT ON player_snapshots TO fpl_debezium;
-- Owned by fpl, like the table. Only inserts: the table is append-only.
SET ROLE fpl;
SELECT 'CREATE PUBLICATION fpl_kafka FOR TABLE player_snapshots WITH (publish = ''insert'')'
WHERE NOT EXISTS (SELECT FROM pg_publication WHERE pubname = 'fpl_kafka') \gexec
RESET ROLE;
SQL
echo "ready: user 'fpl_debezium' and publication 'fpl_kafka'"
echo "moflik's .env needs FPL_DEBEZIUM_PASSWORD with this password; if it changed, then run"
echo "'docker compose up -d --wait' in moflik"
