#!/usr/bin/env bash
# Make this machine's local `fpl` database a copy of the database on the ingestion server.
#
# Why pull instead of fetching locally: only one machine may run the fetchers.
# player_snapshots is append-only and its values can't be re-fetched later, so two
# machines fetching on their own would each hold snapshots the other lacks -- two
# diverging histories that can't be cleanly merged. Every other machine is a
# read-only copy of the one that fetches.
#
# How: pg_dump on the server, streamed over ssh into a temp file, then restored into a NEW
# database (fpl_new) and only swapped in when the restore fully succeeded. A pull that fails
# halfway (network drop, truncated dump) therefore leaves the old database untouched.
# Nothing listens on the network: the dump travels inside the ssh connection.
#
# Steps 2 and 3 run as the admin user inside the local container, because the app's own
# user `fpl` is not allowed to create or drop databases.
#
# Configuration is per machine, so it lives in the environment, not in the repo:
#   REAL_FPL_REMOTE   the ssh host of the server (as in ~/.ssh/config), required.
# Overridable for testing against throwaway databases (never needed in normal use):
#   REAL_FPL_PULL_DB     database to replace (default fpl)
#   REAL_FPL_PULL_OWNER  user who owns it   (default fpl)
#   REAL_FPL_SSH         ssh command        (default ssh)
#   REAL_FPL_PG_CONTAINER local container   (default postgres)
#   REAL_FPL_REMOTE_PGDB database dumped on the server (default fpl). Not the old
#                        REAL_FPL_REMOTE_DB (a path), which is ignored.
set -euo pipefail

: "${REAL_FPL_REMOTE:?set it to the ssh host of the server, e.g. in ~/.zshrc}"
target="${REAL_FPL_PULL_DB:-fpl}"
owner="${REAL_FPL_PULL_OWNER:-fpl}"
ssh_cmd="${REAL_FPL_SSH:-ssh}"
container="${REAL_FPL_PG_CONTAINER:-postgres}"
remote_db="${REAL_FPL_REMOTE_PGDB:-fpl}"
new="${target}_new"

# Resolve the repo from the script's own location, so it works from any directory.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

admin_psql() { docker exec -i "$container" psql -U postgres -v ON_ERROR_STOP=1 -q "$@"; }

dump="$(mktemp -t real_fpl_dump.XXXXXX)"
cleanup() { rm -f "$dump"; }
trap cleanup EXIT

echo "==> 1/3 dumping the server's database"
# -Fc: compressed custom format, which pg_restore can check for completeness.
# --no-owner: the server's owner role is not necessarily ours; step 2 sets the owner.
"$ssh_cmd" "$REAL_FPL_REMOTE" docker exec postgres pg_dump -U postgres -Fc --no-owner "$remote_db" > "$dump"
[[ -s "$dump" ]] || { echo "the dump is empty; local database left untouched" >&2; exit 1; }

echo "==> 2/3 restoring into a fresh database ($new)"
admin_psql -c "DROP DATABASE IF EXISTS $new WITH (FORCE)" -c "CREATE DATABASE $new OWNER $owner"
# --exit-on-error: stop at the first problem instead of carrying on with a half-built copy.
# --role: the objects are created as the app's user, so it owns the tables and can rebuild
# the derived ones.
# --no-acl --no-publications: the server's dump grants to fpl_debezium (setup-stream.sh), a user
# this machine doesn't have, so the restore would fail. Nothing is streamed from a copy.
if ! docker exec -i "$container" pg_restore -U postgres --exit-on-error --no-owner \
        --no-acl --no-publications --role="$owner" -d "$new" < "$dump"; then
    echo "restore failed; dropping $new, local database left untouched" >&2
    admin_psql -c "DROP DATABASE IF EXISTS $new WITH (FORCE)" || true
    exit 1
fi

echo "==> 3/3 swapping it in"
old="${target}_old"
# Never leave a moment with no database: rename old -> target_old and new -> target in ONE
# transaction (ALTER DATABASE ... RENAME is allowed inside one; DROP DATABASE is not), and only
# then drop the old copy. A target_old left by an interrupted run is dropped only when the
# target exists, otherwise it may be the only copy. The first pull has no target to rename.
exists() { [[ "$(admin_psql -Atc "SELECT 1 FROM pg_database WHERE datname = '$1'")" == 1 ]]; }
have_target=0; exists "$target" && have_target=1
if (( have_target )); then
    admin_psql -c "DROP DATABASE IF EXISTS $old WITH (FORCE)"
    # Disconnect everyone (a running UI page, say): a database can't be renamed while in use.
    admin_psql -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname IN ('$target', '$new') AND pid <> pg_backend_pid()" >/dev/null
fi
swap_sql="BEGIN;"
(( have_target )) && swap_sql+=" ALTER DATABASE $target RENAME TO $old;"
swap_sql+=" ALTER DATABASE $new RENAME TO $target; REVOKE CONNECT ON DATABASE $target FROM PUBLIC; COMMIT;"
if ! echo "$swap_sql" | admin_psql >/dev/null; then
    echo "swap failed (someone reconnected?); the old database is still in place as '$target'" >&2
    admin_psql -c "DROP DATABASE IF EXISTS $new WITH (FORCE)" >/dev/null 2>&1 || true
    exit 1
fi
(( have_target )) && admin_psql -c "DROP DATABASE IF EXISTS $old WITH (FORCE)"

# Derived tables (target_rows, model_rows, predictions) are not on the server, so they are
# gone here; scripts/refresh-predict.sh rebuilds them.
REAL_FPL_DSN="${REAL_FPL_DSN:-host=127.0.0.1 dbname=$target user=$owner}" uv run real-fpl status
