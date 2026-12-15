#!/usr/bin/env bash
# Create a database and its own user on the shared Postgres instance (the container named
# `postgres`, see compose.yaml), for one project. Used for `fpl`, `fpl_test` and future projects.
#
#   scripts/create-db.sh <name>
#
# What you get, and why:
#   * a login user <name> that is NOT a superuser and can't create databases or roles, so a
#     project can only damage its own data;
#   * a database <name> owned by that user;
#   * CONNECT revoked from PUBLIC: by default ANY user may connect to ANY database, which
#     would let one project read another's data.
# Safe to re-run: existing user/database are kept, and the password is set again.
#
# The password is asked for here and never taken as an argument: arguments show up in `ps`
# and in shell history. Put the same password in ~/.pgpass (mode 600) so the app, which
# never holds it in code or environment, can log in:
#   127.0.0.1:5432:<name>:<name>:<password>
#
# It runs as the admin user inside the container (`docker exec ... psql -U postgres`), because
# a project's own user is not allowed to create databases.
set -euo pipefail

name="${1:?usage: scripts/create-db.sh <name>}"
container="${REAL_FPL_PG_CONTAINER:-postgres}"

# The name ends up inside SQL text, so keep it to plain identifiers.
[[ "$name" =~ ^[a-z_][a-z0-9_]*$ ]] || { echo "name must match [a-z_][a-z0-9_]*" >&2; exit 2; }

read -r -s -p "password for user '$name': " pw; echo >&2
read -r -s -p "again: " pw2; echo >&2
[[ -n "$pw" && "$pw" == "$pw2" ]] || { echo "passwords empty or different" >&2; exit 2; }
# SQL string literal: double any single quote (backslashes are literal in standard strings).
sq="'"
pw_sql="${pw//$sq/$sq$sq}"

# The SQL goes in on stdin, not on the command line, so the password never appears in `ps`.
# \gexec runs the text a SELECT returns, which is how "create only if missing" is done for
# CREATE ROLE / CREATE DATABASE (they have no IF NOT EXISTS, and CREATE DATABASE can't be
# inside a DO block).
docker exec -i "$container" psql -U postgres -v ON_ERROR_STOP=1 -q <<SQL
SELECT 'CREATE ROLE $name LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE'
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '$name') \gexec
ALTER ROLE $name WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD '$pw_sql';
SELECT 'CREATE DATABASE $name OWNER $name'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '$name') \gexec
REVOKE CONNECT ON DATABASE $name FROM PUBLIC;
SQL
echo "ready: user and database '$name' (add the password to ~/.pgpass)"
