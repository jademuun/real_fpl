# 009: Use the return date in injury news

Status: todo   ·   Area: model   ·   Model tier: sonnet

## Goal
Parse dates from `news` ("Suspended until 5 Dec", "Expected back 2 Dec") so the availability
rule knows exactly which matches a flag covers.

## Context
Current rule (`model/availability.py`): next match x chance/100, all three gameweeks only for
status `u`. Also re-check the horizon rule once more gameweeks finish (evidence so far is GW4
only). `i` with "Unknown return date" is a candidate for all horizons.

## Files to touch
- `src/real_fpl/model/availability.py`
- `tests/test_model.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Unit tests for at least 5 real `news` phrasings, incl. one with no date
- [ ] Flagged-row RMSE vs current `trees_v1_avail`, in the PR

## Out of scope
- Two-part model (003)
