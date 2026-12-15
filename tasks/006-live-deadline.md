# 006: "Live" gameweek is wrong mid-gameweek, and fixtures lag

Status: in progress   ·   Area: ingest + model   ·   Model tier: sonnet
(Re-planned 2026-12-15 against the Postgres code.)

## Goal
"Live" is the first gameweek whose deadline is still ahead, not "last finished + 1", and match
results arrive with every snapshot, without ever training on results whose player stats aren't in
yet.

## Context
- **(a) Wrong live gameweek.** `features/target.py` (the `decisions` step) picks the last
  `decision_gw` as "last fully finished gameweek + 1". Between a deadline and the last match that
  is a gameweek nobody can change any more. Everything downstream (`model/train.py`, the UI, the
  transfer advice) uses the highest `decision_gw`, so fixing `decisions` fixes them all.
- **(b) Fixtures lag.** `fixtures.finished` is refreshed only by `fetch-fpl --all` (daily, 04:00).
  Snapshots run every 4 hours; `/fixtures/` is one cheap request.
- **(c) The trap (b) opens.** `player_gw` still comes only from `--all`, and FPL lists every squad
  player with a **0-minute row before the match**. So after an evening match a snapshot would set
  `finished = 1` while the stats still say 0 for everyone, and `target.py` would store "0 points,
  0 minutes" as the truth and compute form from it. Real example: fixture 146 on 2026-12-14 (84
  rows, 0 minutes). Hence **settled** = `finished = 1` AND the match's `SUM(player_gw.minutes) > 0`.
  Checked: all 900 finished matches on the laptop have at least 1,846 minutes, none has 0.

## Design (decided)
1. **Table `gameweeks`** (season TEXT, gameweek INTEGER, deadline_utc TEXT, PK season+gameweek) in
   `db.py`'s SCHEMA and `FACT_TABLES`. Upserted: FPL moves deadlines. Pure function
   `gameweeks_rows(bootstrap, season)` in `transform/players.py` from `events[].deadline_time`
   (stored as served, "2026-08-21T17:30:00Z"). Written by `ingest_snapshot` **after** the
   snapshot append: nothing may put the snapshot at risk, it can't be re-fetched.
2. **`fetch-fpl` fetches fixtures in every run** (`--snapshot` and `--all`), once, before the
   histories. A failure prints a yellow warning, rolls back, and the run continues (same pattern
   and reason as the entry fetch above it). Update the `--snapshot` help text ("one request").
3. **`decisions` in `target.py`**: last t = the first gameweek with `deadline_utc > now`, per
   season. Deadlines known but all past: the season's last gameweek. A season with no rows in
   `gameweeks` (closed seasons; a database pulled before the server has this code): today's rule,
   unchanged. `build_target` and `build_all` take `now: datetime | None = None` (default: current
   UTC) so tests don't depend on the date. Compare as text in the stored format, as
   `web/queries.py:upcoming_gameweek` does. Deadlines still start at GW2.
4. **Use settled, not finished, in the features**: in `target.py` (as-of match and `points` /
   `actual_minutes`) and `model_rows.py` (`team_match`). Compute it once (e.g. the
   `team_fixtures` temp table or a small temp table both use). An unsettled match has NULL points
   (a row to predict, like an unplayed one) and is nobody's as-of match. A player with no row in a
   *settled* match still scores 0 (he left the club), as today.
   Watch the running totals: check that a later deadline's features can't include the 0-minute
   rows of an unsettled match (`player_running` contains every `player_gw` row; the as-of join
   limits it, but a club whose older match is unsettled while a newer one is settled would
   count the zeros). Exclude unsettled matches there too if so, and test it.
5. **Risers page** (`web/queries.py:risers_input`): same trap, so club matches must be settled,
   not just finished. Leave the other UI queries alone; `next_gameweek` just gets fresher.

## Files to touch
- `src/real_fpl/sources/fpl.py`, `src/real_fpl/cli.py`, `src/real_fpl/transform/players.py`,
  `src/real_fpl/db.py`
- `src/real_fpl/features/target.py`, `src/real_fpl/features/model_rows.py` (settled only; no
  change to `FEATURES`)
- `src/real_fpl/web/queries.py` (`risers_input`, and the outdated "weekly" comment in
  `upcoming_gameweek`)
- Tests: `tests/test_transforms.py`, `tests/test_features.py`, `tests/test_entry.py`,
  `tests/test_web.py`, `tests/test_db.py` if needed
- `README.md` (what each timer fetches), `PLAN.md` and this file (status lines only)

## Acceptance checks
- [ ] `uv run pytest -q` passes, `test_no_feature_sees_the_future` included
- [ ] Test: GW5's deadline passed, GW5 partly played: highest `decision_gw` = 6; GW5's unplayed
      rows have NULL points
- [ ] Tests: no deadlines stored → today's rule; all deadlines past → the last gameweek
- [ ] Test: a match that is finished but all 0 minutes → NULL points, not anyone's as-of match,
      not in team form; and a blank/double gameweek still behaves as before
- [ ] Test: `--snapshot` fetches fixtures; a fixtures failure (a database error included) leaves
      the snapshot stored, exits 0, and `--all` still runs the histories
- [ ] Test: `risers_input` skips an unsettled match
- [ ] **No change on today's data:** on the laptop, `target_rows` and `model_rows` are identical
      before and after `uv run real-fpl build-features` (no deadlines stored yet, so old rule)
- [ ] **Dry run on real data, rolled back:** a scratch script (not committed) inserts this
      season's GW15-17 deadlines (first kickoff minus 90 min), sets GW15's fixtures to finished,
      runs `build_target(conn, keep_temp=True)` and reports: live = 16; fixture 146 has NULL
      points; the other 9 have points. Then `rollback()`, and confirm nothing was stored
- [ ] Raw responses still archived before parsing (invariant 2)

## Out of scope
- Any fetch on the laptop; systemd units; `train` and its models
- Fetching player stats more often, or from `event/{gw}/live/`
