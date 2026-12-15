# 013a: Nightly backup on the server

Status: todo (after 013)   ·   Area: ingest   ·   Model tier: sonnet

## Goal
Every night the server saves every Postgres database and the raw archive to its second disk, so a failed main
disk or a bad write doesn't cost us `player_snapshots`, which can never be fetched again.

## Context
- The backup disk is mounted on the server; its path comes from `REAL_FPL_BACKUP_DIR`, not the repo.
- The Postgres instance is shared between projects (013), so a new project's database must be backed
  up without anyone remembering to add it.
- It doesn't protect against losing the whole machine. A copy elsewhere is a later step.

## Files to touch
- `scripts/backup-db.sh` (new), `README.md`

## Design
- List the databases from `pg_database` (skipping templates and `postgres`), then run `pg_dump -Fc`
  on each through `docker exec postgres`, so one project can be restored without the others.
- Also `pg_dumpall --globals-only`: users and their permissions live outside any single database.
  It contains password hashes, so every backup file is readable by its owner only (mode 600).
- Write to a temporary name, check with `pg_restore --list`, then rename. A half-written dump never
  looks like a good one. If one database fails, still back up the rest, then exit non-zero.
- Keep 30 daily dumps per database. Delete a database's old ones only after its dump succeeded.
- Copy only new files from `data/raw/`, and never delete from the copy.
- **Stop with an error unless `REAL_FPL_BACKUP_DIR` is on a mounted disk** (`findmnt --target`,
  not `/`). Otherwise an unmounted disk means quietly filling the main one.
- A systemd user timer at 05:00, after the 04:00 full fetch (set up by the planner, not committed).

## Acceptance checks
- [ ] A dump restored into a scratch database has the same row counts as the live one
- [ ] A newly created database is in the next backup with no change to the script
- [ ] With the disk unmounted, the script exits non-zero and writes nothing
- [ ] A 31st dump removes the oldest; a failed dump removes nothing

## Out of scope
- Off-machine copies, alerts, backing up derived tables separately
