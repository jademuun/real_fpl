# 013a: Nightly backup on the server

Area: ingest   ·   Model tier: sonnet

## Goal
Every night the server saves every Postgres database and the raw archive to its second disk, so a
failed main disk or a bad write doesn't cost us `player_snapshots`, which can never be fetched again.

## Context
- The Postgres instance (container `postgres`) is shared between projects (013), so a new
  project's database must be backed up without anyone remembering to add it.
- The server has bash 5, GNU tools and `findmnt`, but no `rsync` and no Postgres client tools:
  `pg_dump`, `pg_dumpall`, `pg_restore` and `psql` run through `docker exec`. The tests also run
  on the Mac laptop (bash 3.2, BSD tools, no `findmnt`), so avoid `mapfile`, `find -printf`,
  negative `head -n` and `cp --update`. The reverse too: nothing BSD-only. Get sizes with `wc -c`
  or `du`, not `stat`.
- Sizes at the time of writing: database 138 MB (a dump is about 30 MB), raw archive 118 MB in
  15,000 files, backup disk 480 GB free.
- It doesn't protect against losing the whole machine. A copy elsewhere is a later step.

## Files to touch
- `scripts/backup-db.sh` (new), `tests/test_backup.py` (new), `README.md`

## Design
**Settings** (environment, like `pull-db.sh`): `REAL_FPL_BACKUP_DIR` (required),
`REAL_FPL_PG_CONTAINER` (default `postgres`), `REAL_FPL_RAW_DIR` (default `data/raw` in the repo
the script lives in).

**Layout** under `REAL_FPL_BACKUP_DIR`:
```
postgres/<db>/<db>-YYYY-MM-DD.dump
postgres/_globals/globals-YYYY-MM-DD.sql
real_fpl/raw/<same paths as data/raw>
```
Dates are the server's local date. A second run on one day replaces that day's file, so running
it by hand can't push older days out.

1. **Refuse an unmounted disk.** Before writing anything, stop with an error unless the directory
   exists and `findmnt -n -o TARGET --target <dir>` succeeds for it and prints neither `/` nor the
   mount that holds `REAL_FPL_RAW_DIR` (ask `findmnt` for both; if the raw folder is missing, only
   the `/` rule applies and step 7 reports it). An unmounted disk leaves an empty folder that would
   quietly fill the main disk, and a backup on the same disk as the original is no backup.
2. **`umask 077`**: dumps hold private data and the globals file holds password hashes, so files
   are mode 600 and new folders 700.
3. **Databases.** List them from `pg_database` where `datallowconn AND NOT datistemplate AND
   datname <> 'postgres'`. An empty list or a failed query is an error, not "nothing to do".
   `pg_dump -U postgres -Fc` each one, so one project can be restored without the others.
4. **Globals.** `pg_dumpall -U postgres --globals-only`: users and their passwords live outside
   any single database. Complete only if it contains `PostgreSQL database cluster dump complete`.
5. **Check, then rename.** Write to a fixed name `.partial` in the target folder (a leftover from
   a killed run is overwritten by the next), check it, then `mv` it into place. Check a dump by
   feeding it on stdin to `pg_restore --file=/dev/null`, which reads all the data. **Not
   `--list`**: that reads only the table of contents at the start, and accepted a dump cut to 60%
   (tested 2026-12-29).
6. **Keep the 30 newest** files per database, and of the globals. Dates in the names sort, so no
   mtimes. Prune a folder only after its own new file is in place, and only files matching its
   exact name pattern. A dropped database keeps its old dumps, because nothing prunes them.
7. **Raw archive.** A source folder that is missing or holds no files is a failure (a wrong path
   would otherwise report "0 new files" every night); everything already copied is a success. Copy each file missing from the copy, through `.partial` + `mv` so a killed
   run can't leave a short file that later runs skip. Never overwrite, never delete. Skip files
   changed in the last 10 minutes (`find -mmin`): `Fetcher._archive` writes them in place, so a
   running fetch may not be finished; the next night takes them. Listing all 15,000 files is
   fine, starting several processes for each of them every night is not: work out the missing
   ones first (`comm` on two sorted lists).
8. **One failure doesn't stop the rest.** Each database, the globals and the raw copy are tried
   whatever happened to the others. Failures go to stderr by name; exit 1 if there were any.
   Beware: `set -e` is switched off inside a function called from `if` or `||`, so check each
   step explicitly.

Print one line per item with its size, for the systemd journal.

**README**: a "Backups" section under the daily run: what is saved and where, the variable, how to
restore one database into a new one (`CREATE DATABASE <new> OWNER <user>`, `pg_restore
--exit-on-error`, `REVOKE CONNECT ON DATABASE <new> FROM PUBLIC`, compare, swap; without `--create`
a restore doesn't bring back the owner or that REVOKE, see `create-db.sh` and `pull-db.sh`), that
the globals file comes first on an empty server, and that it doesn't cover losing the machine.
Add the script to the scripts list.

## Tests
`tests/test_backup.py` runs the script with `subprocess`, with fake `docker` and `findmnt`
programs first on `PATH` and `tmp_path` as the backup disk. No Docker and no real database. The
fake `docker` rejects `pg_restore --list`, so the weak check can't pass.

## Acceptance checks
- [ ] `uv run pytest -q` passes; `bash -n scripts/backup-db.sh` is clean
- [ ] Tests cover: two databases and the globals written with mode 600; a database added to the
      fake list appears with no other change; unmounted disk (`findmnt` prints `/`, or
      fails, or prints the raw folder's mount) exits non-zero and writes nothing; one failing dump leaves its old files alone, still backs
      up the other database and exits non-zero; the same for a dump that fails its check; a 31st
      dump removes only the oldest; a second run on one day leaves one file; raw files are copied,
      an existing copy is not overwritten, a file deleted from the source stays in the copy, a
      file changed just now is skipped, a missing or empty raw folder exits non-zero but the
      databases are still backed up
- [ ] On the laptop, with the real container and a fake `findmnt`, a dump of `fpl` restored into a
      scratch database has the same row count in every table; the scratch database is dropped.
      The same dump cut to 60% is rejected by the script's check command

## Rollout (planner, on the server, not committed)
- A systemd user service and timer at 05:00, `Persistent=true`, after the 04:00 full fetch (which
  took 6 minutes on 29 Dec). Run once by hand, repeat the row count check against that dump, then
  look at the first night's journal.
- `ExecStartPre` waits up to 2 minutes for `pg_isready`: a run caught up at boot can start before the
  container is ready, and a user unit can't order itself after the system's Docker.

## Out of scope
- Off-machine copies, alerts when a backup fails, backing up derived tables separately, `.env` and
  systemd files, changing how `Fetcher._archive` writes
