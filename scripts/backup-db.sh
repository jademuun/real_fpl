#!/usr/bin/env bash
# Save every database on the shared Postgres instance, its users, and the raw response archive
# to a second disk. Meant to run nightly on the server: player_snapshots can never be fetched
# again, so a failed main disk or a bad write must not take the only copy with it.
#
# Layout under REAL_FPL_BACKUP_DIR (dates are this machine's local date):
#   postgres/<db>/<db>-YYYY-MM-DD.dump           the 30 newest per database
#   postgres/_globals/globals-YYYY-MM-DD.sql     the 30 newest (users and password hashes)
#   real_fpl/raw/<same paths as data/raw>        only ever added to
#
# Configuration is per machine, so it lives in the environment:
#   REAL_FPL_BACKUP_DIR    a folder on the second disk, required
#   REAL_FPL_PG_CONTAINER  Postgres container (default postgres)
#   REAL_FPL_RAW_DIR       raw archive (default data/raw in this repo)
#
# The databases are listed from Postgres each time, so a new project's database is backed up
# without anyone remembering to add it.
#
# No `set -e`, on purpose: one failing item must not stop the others, and bash switches -e off
# anyway inside a function called from `if` or `||`. So every step is checked by hand.
set -uo pipefail

# Must run on the server (bash 5, GNU tools) and in the tests on a Mac (bash 3.2, BSD tools).

die() { echo "backup: $*" >&2; exit 1; }

unset CDPATH
backup="${REAL_FPL_BACKUP_DIR:-}"
[[ -n "$backup" ]] || die "set REAL_FPL_BACKUP_DIR to a folder on the backup disk"
container="${REAL_FPL_PG_CONTAINER:-postgres}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || die "can't find the repo"
raw="${REAL_FPL_RAW_DIR:-$repo_root/data/raw}"

# Refuse an unmounted disk, before writing anything. It leaves an empty folder behind that
# would quietly fill the main disk, and a copy on the original's disk is no backup.
mount_of() { findmnt -n -o TARGET --target "$1"; }
[[ -d "$backup" ]] || die "$backup is not a directory (is the disk mounted?)"
backup_mount="$(mount_of "$backup")" && [[ -n "$backup_mount" ]] \
    || die "findmnt can't tell which disk $backup is on"
[[ "$backup_mount" != / ]] || die "$backup is on the main disk (is the backup disk mounted?)"
# A missing raw folder has no disk to compare with; the raw step reports it.
if [[ -d "$raw" ]]; then
    raw_mount="$(mount_of "$raw")" && [[ -n "$raw_mount" ]] \
        || die "findmnt can't tell which disk $raw is on"
    [[ "$backup_mount" != "$raw_mount" ]] || die "$backup is on the same disk as $raw"
fi

# Dumps hold private data and the globals file holds password hashes: files 600, folders 700.
umask 077
today="$(date +%F)" || die "can't get the date"
day='[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
keep=30
failures=0

fail() { echo "FAILED $*" >&2; failures=$((failures + 1)); }
size_of() { du -sh "$1" | awk '{print $1}'; }

# Delete all but the newest $keep of the given files. They arrive from a glob, so sorted by
# name, and the date in the name makes that oldest first (no need to trust mtimes).
prune() {
    local excess=$(($# - keep)) status=0
    while ((excess > 0)); do
        rm -f -- "$1" || status=1
        shift
        excess=$((excess - 1))
    done
    return $status
}

# A dump is good only if pg_restore can read ALL of it. Not --list: that reads just the table
# of contents at the start, and accepts a dump cut off halfway through the data.
check_dump() { docker exec -i "$container" pg_restore --file=/dev/null < "$1"; }
check_globals() { grep -q 'PostgreSQL database cluster dump complete' "$1"; }

# save <label> <folder> <prefix> <suffix> <check> <command...>
# Write the command's output to .partial, check it, then rename it into place, so a file with a
# dated name is always a complete one. Old files are pruned only once the new one is there.
save() {
    local label="$1" dir="$2" prefix="$3" suffix="$4" check="$5"
    shift 5
    local partial="$dir/.partial" final="$dir/$prefix-$today$suffix"
    mkdir -p "$dir" || { fail "$label: can't create $dir"; return; }
    # Remove a killed run's leftover: overwriting it would keep whatever mode it has.
    rm -f "$partial" || { fail "$label: can't remove $partial"; return; }
    "$@" > "$partial" || { fail "$label: dump failed"; rm -f "$partial"; return; }
    "$check" "$partial" || { fail "$label: the dump is incomplete"; rm -f "$partial"; return; }
    mv -f "$partial" "$final" || { fail "$label: can't rename $partial"; return; }
    echo "$label: $(size_of "$final") $final"
    # $prefix is quoted, so only the date part is a pattern.
    prune "$dir/$prefix"-$day"$suffix" || fail "$label: can't remove old files in $dir"
}

backup_databases() {
    local list db
    list="$(docker exec "$container" psql -U postgres -At -v ON_ERROR_STOP=1 -c \
        "SELECT datname FROM pg_database
         WHERE datallowconn AND NOT datistemplate AND datname <> 'postgres'
         ORDER BY datname")" || { fail "databases: can't list them"; return; }
    # There is always at least one project, so an empty list means something is wrong.
    [[ -n "$list" ]] || { fail "databases: the list is empty"; return; }
    # Read on fd 3, so nothing inside the loop can swallow the rest of the list from stdin.
    while IFS= read -r db <&3; do
        # The name becomes a folder name.
        case "$db" in
            */* | . | .. | _globals) fail "database $db: unusable as a folder name"; continue ;;
        esac
        save "database $db" "$backup/postgres/$db" "$db" .dump check_dump \
            docker exec "$container" pg_dump -U postgres -Fc -d "$db"
    done 3<<< "$list"
}

# Copy the files the backup doesn't have yet. Never overwrites and never deletes: an archived
# response doesn't change, so a difference would mean damage we don't want to copy.
backup_raw() {
    local dest="$backup/real_fpl/raw" rel dir copied=0
    [[ -d "$raw" ]] || { fail "raw: $raw is missing"; return; }
    mkdir -p "$dest" || { fail "raw: can't create $dest"; return; }

    # Work out what is missing by comparing two sorted lists, so that a normal night doesn't
    # start processes for each of the thousands of files already copied.
    (cd "$raw" && find . -type f) > "$work/all" || fail "raw: can't list all of $raw"
    # An empty source is most likely a wrong path, which would report "0 new" every night.
    [[ -s "$work/all" ]] || { fail "raw: no files in $raw"; return; }
    # Files changed in the last 10 minutes may still be being written (the fetcher writes in
    # place); the next night takes them.
    (cd "$raw" && find . -type f ! -mmin -10) | LC_ALL=C sort > "$work/source" \
        || fail "raw: can't list all of $raw"
    (cd "$dest" && find . -type f) | LC_ALL=C sort > "$work/copy" \
        || fail "raw: can't list all of $dest"
    LC_ALL=C comm -23 "$work/source" "$work/copy" > "$work/missing" \
        || { fail "raw: can't compare the file lists"; return; }

    while IFS= read -r rel <&3; do
        rel="${rel#./}"
        dir="$dest"
        [[ "$rel" != */* ]] || dir="$dest/${rel%/*}"
        [[ -d "$dir" ]] || mkdir -p "$dir" || { fail "raw $rel: can't create $dir"; continue; }
        [[ ! -e "$dest/$rel" ]] || { fail "raw $rel: something is already there"; continue; }
        # Through .partial, so a killed run can't leave a short file that later runs would skip.
        rm -f "$dir/.partial" \
            && cp "$raw/$rel" "$dir/.partial" \
            && mv "$dir/.partial" "$dest/$rel" \
            || { fail "raw $rel: copy failed"; rm -f "$dir/.partial"; continue; }
        copied=$((copied + 1))
    done 3< "$work/missing"
    echo "raw: $copied new files, $(size_of "$dest") in $dest"
}

backup_databases
# Users and their passwords live outside any single database.
save globals "$backup/postgres/_globals" globals .sql check_globals \
    docker exec "$container" pg_dumpall -U postgres --globals-only

if work="$(mktemp -d)"; then
    trap 'rm -rf "$work"' EXIT
    backup_raw
else
    fail "raw: can't create a temporary folder"
fi

if ((failures > 0)); then
    echo "backup: $failures failure(s)" >&2
    exit 1
fi
