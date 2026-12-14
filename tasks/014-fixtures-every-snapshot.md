# 014: Fetch fixtures with every snapshot

Status: todo   ·   Area: ingest   ·   Model tier: sonnet (planned with the main agent 2026-12-14)

## Goal
Refresh `fixtures` on every `fetch-fpl --snapshot` run (every 4 h on the server), not only in
the weekly `--all`. FPL changes difficulty ratings, kickoff times, postponements and newly
scheduled double gameweeks during the week; today we can lag by up to 7 days. 012c's fixture
outlook and the model's gameweek assignment both read `fixtures`.

## Context
- Erik noticed FPL's difficulty ratings had changed on the official site (2026-12-14).
- `ingest_fixtures` (`src/real_fpl/sources/fpl.py`) is **one request** for all 380 matches,
  archived raw-first and upserted on its key, so running it more often is safe and cheap.
  Today it runs only under `if all_:` in `fetch_fpl` (`src/real_fpl/cli.py`).
- Server schedule (README): `--snapshot` every 4 h, `--all` Mondays 08:30. Unchanged.
- `fixtures` is overwritten on each fetch (no history of FDR or kickoff); that stays as it is:
  readers want the current value, and the raw archive keeps every past response.
- The archived TO_DO (`docs/TO_DO.archive-2026-12-09.md`, line ~200) already listed this option.

## Decisions (don't revisit)
- In `fetch_fpl`, call `ingest_fixtures` for both `--snapshot` and `--all`, right after the
  snapshot is stored and before the entry fetch.
- Like the entry fetch, a fixtures failure must **not** cost the snapshot (already stored, and
  the part that can never be re-fetched): catch it, print a yellow line, carry on. Same rule
  in `--snapshot` and `--all`, so behaviour is predictable.
- Update the `--snapshot` help text ("Bootstrap + fixtures (two requests).") and the README
  table/commands; `--all` stays "+ every player's match history".
- No change to the tables, the transform or the server timers.

## Files to touch
- `src/real_fpl/cli.py`
- `README.md`
- `tests/` (a test of `fetch_fpl --snapshot` with stand-in source functions: fixtures ingested;
  a raising `ingest_fixtures` still leaves the snapshot stored and exits 0)
- `PLAN.md` (this task's status line only)

## Acceptance checks
- [ ] `uv run pytest -q` passes, no network
- [ ] Never run `fetch-fpl` on the laptop. After merge, on the server (Erik): `git pull --ff-only`,
      `uv run real-fpl fetch-fpl --snapshot` prints a `fixtures 380 rows` line, and
      `SELECT max(fetched_at) FROM raw_fetches WHERE url LIKE '%/fixtures/%'` is from that run

## Out of scope
- Keeping a history of FDR or kickoff changes
- Changing the timers or `--all`
