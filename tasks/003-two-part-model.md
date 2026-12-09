# 003: Two-part model: P(plays) x points-if-played

Status: todo   ·   Area: model   ·   Model tier: sonnet (plan with the main agent first)

## Goal
Most rows are 0 because the player didn't play. Model "will he play?" separately from "how good
when he plays?" and multiply, then check it beats `trees_v1_avail`.

## Context
See `docs/modelling.md`. The injury flag (`model/availability.py`) should then feed P(plays)
instead of multiplying the final number; that also answers the open question of showing
"expected X if fit". Evaluate on the season-based split, squared error and Poisson deviance.

## Files to touch
- `src/real_fpl/model/train.py`, `src/real_fpl/model/availability.py`
- `src/real_fpl/model/evaluate.py` (only to add the new version to the comparison)
- `tests/test_model.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes, incl. `test_no_feature_sees_the_future`
- [ ] `uv run real-fpl train` prints the new version next to `trees_v1_avail`; record both
      scores in the PR description
- [ ] New `model_version` name; old versions still written (contract unchanged)

## Out of scope
- New features (tasks 004, 005, 007); UI changes; `docs/contracts.md` changes
