# 004a: Last-season features

Status: later (finish before August 2027)   ·   Area: model + ingest   ·   Model tier: sonnet   ·   After: 004

## Goal
Every look-back restarts in August, so before GW2 the model describes a player by one match.
Add what he did the season before, to improve predictions in the first weeks of a season.
By mid-season expect little difference.

## Context
> **Updated 2026-12-16:** 015 does the 2023-24 backfill (and 2022-23), and both seasons do get
> `model_rows` rows: `train.load` keeps them out of training instead, and 016 decides whether to
> train on them. Where the points below say otherwise, this note wins. Revise before starting.

Agreed with Erik 2026-12-15; split out of 004.

- **Three features** from season S-1: points per match, minutes per match, xGI per 90.
  Constant through season S. NULL if he wasn't in the league in S-1 (trees handle NULL).
  The points one excludes defensive-contribution points, for the reason given in 004.
- **Compute from `player_gw`, never `player_season`**: the latter lacks ~27% of players who
  later left the league, which would leak the future.
- **Join on `opta_code`** (element ids are reassigned between seasons).
- Coverage today: 72% of 2026-27 rows and 67% of 2025-26 rows have a previous season. 2024-25
  rows have none, because 2023-24 isn't stored. Tuning trains on 2024-25 alone, so without
  2023-24 validation can't say whether the features help.
- **So backfill 2023-24 first**: one run of `fetch-historical`, on the server only, after
  confirming with Erik. Before that, check the mirror's 2023-24 files have the needed columns
  (not checked yet).
- **2023-24 is a look-back source only**: it must not add rows to `model_rows`, or the final
  refit would train on it. Using it as a training season is a separate decision.

## Files to touch
- `config/sources.yaml` (`historical.seasons`), `docs/data-sources.md` (approved seasons)
- `src/real_fpl/features/target.py` and/or `model_rows.py`
- `docs/modelling.md`
- `tests/test_features.py`
- `PLAN.md` (only this task's line)

## Acceptance checks
- [ ] `uv run pytest -q` passes, incl. `test_no_feature_sees_the_future`
- [ ] Tests: values match a hand-computed previous season; NULL for a newcomer; a player who
      left after S-1 doesn't change anyone's row; no `model_rows` rows for 2023-24
- [ ] PR shows validation RMSE before/after, overall and separately for decision GW 2-6
- [ ] Ship only if GW 2-6 improves and overall is no worse

## Out of scope
- Training on 2023-24
- Form carried over the summer for clubs (team and opponent features)
