# 004: Fix DEF under-prediction; add last-season features

Status: todo   ·   Area: model   ·   Model tier: sonnet

## Goal
Defenders are under-predicted (bias about -0.19) because 2024-25 had no defensive-contribution
points. Add a rules-era feature or season weights, plus last-season features.

## Context
Last-season features: pts/match, minutes/match, xGI/90 of season S-1, computed from `player_gw`,
NOT `player_season` (it lacks ~27% of players who later left: survivorship leak). 2024-25 rows
would need 2023-24 backfilled: ask before fetching anything (and only the server fetches).

## Files to touch
- `src/real_fpl/features/model_rows.py`
- `src/real_fpl/model/train.py` (only if season weights are used)
- `tests/test_features.py`, `tests/test_model.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes, incl. `test_no_feature_sees_the_future`
- [ ] Per-position bias table before/after in the PR; DEF bias closer to 0
- [ ] Overall validation score no worse than `trees_v1_avail`

## Out of scope
- Backfilling 2023-24; the two-part model (003)
