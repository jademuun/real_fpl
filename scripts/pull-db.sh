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
#   REAL_FPL_REMOTE_DB   database dumped on the server (default fpl)
set -euo pipefail

: "${REAL_FPL_REMOTE:?set it to the ssh host of the server, e.g. in ~/.zshrc}"
target="${REAL_FPL_PULL_DB:-fpl}"
owner="${REAL_FPL_PULL_OWNER:-fpl}"
ssh_cmd="${REAL_FPL_SSH:-ssh}"
container="${REAL_FPL_PG_CONTAINER:-postgres}"
remote_db="${REAL_FPL_REMOTE_DB:-fpl}"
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
if ! docker exec -i "$container" pg_restore -U postgres --exit-on-error --no-owner \
        --role="$owner" -d "$new" < "$dump"; then
    echo "restore failed; dropping $new, local database left untouched" >&2
    admin_psql -c "DROP DATABASE IF EXISTS $new WITH (FORCE)" || true
    exit 1
fi

echo "==> 3/3 swapping it in"
# The restored copy is only now allowed to replace the old one. WITH (FORCE) disconnects
# anyone still connected (a running UI page, for example). A UI request that lands between the
# DROP and the RENAME can't connect and shows its "data refreshing" page.
admin_psql -c "DROP DATABASE IF EXISTS $target WITH (FORCE)" \
           -c "ALTER DATABASE $new RENAME TO $target" \
           -c "REVOKE CONNECT ON DATABASE $target FROM PUBLIC"   # a dump doesn't carry this

# Derived tables (target_rows, model_rows, predictions) are not on the server, so they are
# gone here; scripts/refresh-predict.sh rebuilds them.
REAL_FPL_DSN="${REAL_FPL_DSN:-host=127.0.0.1 dbname=$target user=$owner}" uv run real-fpl status
