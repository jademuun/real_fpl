# 013a: Nightly backup on the server

Status: todo (after 013)   ·   Area: ingest   ·   Model tier: sonnet

## Goal
Every night the server saves the database and the raw archive to its second disk, so a failed main
disk or a bad write doesn't cost us `player_snapshots`, which can never be fetched again.

## Context
- The backup disk is mounted on the server; its path comes from `REAL_FPL_BACKUP_DIR`, not the repo.
- It doesn't protect against losing the whole machine. A copy elsewhere is a later step.

## Files to touch
- `scripts/backup-db.sh` (new), `README.md`

## Design
- `pg_dump -Fc` through `docker exec fpl-postgres`, to a temporary name, checked with
  `pg_restore --list`, then renamed. A half-written dump never looks like a good one.
- Keep 30 daily dumps. Delete old ones only after tonight's succeeded.
- Copy only new files from `data/raw/`, and never delete from the copy.
- **Stop with an error unless `REAL_FPL_BACKUP_DIR` is on a mounted disk** (`findmnt --target`,
  not `/`). Otherwise an unmounted disk means quietly filling the main one.
- A systemd user timer at 05:00, after the 04:00 full fetch (set up by the planner, not committed).

## Acceptance checks
- [ ] A dump restored into a scratch database has the same row counts as the live one
- [ ] With the disk unmounted, the script exits non-zero and writes nothing
- [ ] A 31st dump removes the oldest; a failed dump removes nothing

## Out of scope
- Off-machine copies, alerts, backing up derived tables separately
