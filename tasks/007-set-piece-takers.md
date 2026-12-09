# 007: Set-piece taker feature

Status: todo   ·   Area: model   ·   Model tier: sonnet

## Goal
Penalty, corner/indirect and direct free-kick order as features.

## Context
Only the live bootstrap has the order. For 2026-27 it's recoverable point-in-time from the
archived daily bootstraps in `data/raw/`; past seasons only have end-of-season values (leak, do
not use). A penalty taker's xG already partly reflects it.

## Files to touch
- `src/real_fpl/transform/players.py` (parse from archive), `src/real_fpl/db.py`
- `src/real_fpl/features/model_rows.py`
- `tests/test_transforms.py`, `tests/test_features.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes, incl. `test_no_feature_sees_the_future`
- [ ] Feature is NULL (not 0) for seasons without point-in-time data

## Out of scope
- Any new fetching
