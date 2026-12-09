# 005: Schedule-adjusted opponent strength

Status: todo   ·   Area: model   ·   Model tier: sonnet

## Goal
Raw xG averages punish a team that just played strong opponents. Fit attack/defence ratings on
matches before t only (Poisson: xG_ij ~ attack_i x defence_j x home) and use them as features.

## Context
Measured on 2025-26 at GW5: a one-step adjustment lifted corr(early xG, full-season xG) from
0.72 to 0.75. FPL's FDR is never a feature (revised retroactively; end-of-season values leak).

## Files to touch
- `src/real_fpl/features/model_rows.py` (or a new `features/ratings.py`)
- `tests/test_features.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes, incl. `test_no_feature_sees_the_future`
- [ ] A test proving ratings at fixture t use only matches before t
- [ ] Validation score with vs without the new features, in the PR

## Out of scope
- FDR history; UI changes
