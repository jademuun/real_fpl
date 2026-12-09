# 008: Make defensive contribution position-aware

Status: todo   ·   Area: model   ·   Model tier: haiku (small) or sonnet

## Goal
`defensive_contribution` means different things by position: DEF score at CBIT >= 10, MID at
CBIRT >= 12, FWD/GK can't score DC points. Make the feature comparable and document it.

## Context
Check first what the column holds for FWD/GK rows. Options: share of threshold reached, or a
hit flag; NULL for FWD/GK rather than 0. Document at the column definition in `db.py`.

## Files to touch
- `src/real_fpl/features/model_rows.py`, `src/real_fpl/db.py` (comment only)
- `tests/test_features.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Test: a FWD row gets NULL, a DEF with CBIT 10 gets 1.0 (or hit = 1)

## Out of scope
- Changing the stored raw column
