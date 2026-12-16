# real_fpl — project instructions

Loaded into every session and every subagent, so it stays short: rules that are expensive to
rediscover. Details live in the files linked below; read them when your task touches that area.

## What this project is

Ingest Premier League player data, then predict FPL points so we know whom to buy and sell.
Target: **FPL points per match, for each of a player's fixtures in the next 3 gameweeks**, with a
`horizon` column 0/1/2. Features live in `model_rows` (`src/real_fpl/features/model_rows.py`),
each measured as of `asof_fixture_id`; a model reads only `FEATURES` (v3 adds `FEATURES_LAST`). Any new feature must keep
`test_no_feature_sees_the_future` passing. Compare models on squared error or Poisson deviance
(not MAE, most rows are 0), on a **season-based split, never random**.

## Commands

```bash
uv run pytest
uv run real-fpl build-features           # rebuild derived tables (~7 s)
uv run real-fpl train                    # evaluate, then write live predictions (~35 s)
scripts/refresh-predict.sh               # laptop: pull-db + build-features + train (~1 min)
uv run real-fpl status
uv run real-fpl fetch-fpl --snapshot     # SERVER ONLY
uv run real-fpl fetch-fpl --all          # SERVER ONLY (~6 min)
uv run real-fpl fetch-cups               # SERVER ONLY (cup matches; --season 2024-25 for backfill)
uv run real-fpl reparse-entry            # SERVER ONLY
```

Always `uv run`: the system Python is PEP 668 externally-managed, so `python`/`pip` won't work.

## The three invariants (breaking one is a correctness bug)

1. **`opta_code` is the player join key.** Never join on names or `fpl_element_id` (reassigned
   between seasons). Teams join on `pulse_id`.
2. **Raw responses are archived before parsing** (`Fetcher.get_json` → `data/raw/`). Never add a
   code path that parses without archiving.
3. **`player_snapshots` is append-only** (Postgres triggers enforce it, TRUNCATE included). Use `db.append()` there,
   `db.upsert()` elsewhere. If a trigger fires, fix the caller, not the trigger.

## Data and machines

- The home server runs `master` and is the **only machine that fetches**. Never run `fetch-fpl`,
  `fetch-historical` or `fetch-cups` on the laptop: two fetchers would fork the append-only history.
- Both machines run Postgres 17 in Docker (`compose.yaml`, copied to `~/services/postgres`). The
  laptop's `fpl` database is a copy, replaced by `scripts/pull-db.sh` (a dump over ssh);
  afterwards rebuild derived tables. Every worktree shares it (`REAL_FPL_DSN`, default
  `host=127.0.0.1 dbname=fpl user=fpl`; the password lives in `~/.pgpass`, never in code or env).
  Only a model task may write it (`build-features`, `train`), and only one at a time; UI code uses
  a **read-only session** (`db.connect(readonly=True)`) and treats a missing table, a lock or no
  connection as "data refreshing". Tests use a schema per test in the `fpl_test` database.
- Modelling decisions (target, double/blank gameweeks, model ladder): `docs/modelling.md`.
- Sources: see `docs/data-sources.md` (decided, don't re-litigate).
- Table contracts between model and UI: see `docs/contracts.md`. Change that file first.

## Workflow (details: `docs/operations.md`)

- The main checkout `~/repos/real_fpl` stays on `master` and is the planner's home. **Never commit
  to `master`**; it only receives PRs.
- Task state, order and ideas live on the Notion board (page `real_fpl`), never in the repo.
  Subagents don't touch it. Each task is one spec in `tasks/NNN-name.md` and is built on branch
  `task/NNN-name` in worktree `~/repos/real_fpl-wt/NNN-name`.
- Subagents: `researcher` (read-only), `spec-critic` (checks a spec before it's built),
  `implementer` (one spec, one worktree), `reviewer` (tests + spec check). Only run tasks in parallel when their "Files to touch" don't overlap.
- Never resolve a `uv.lock` conflict by hand: take either side, then `uv lock`.

## Conventions

- Settled facts are upserted on natural keys, so every command is safe to re-run.
- Endpoints and rate limits live in `config/sources.yaml`, not in code.
- `src/real_fpl/transform/` holds pure functions (no network, no DB). Tests use committed samples
  in `tests/fixtures/`, never the live API.
- Never commit `data/`, `.venv/`, or anything naming the server or the tracked FPL team id.
- Explain *why* in comments. This project is also for learning how such systems are built.
