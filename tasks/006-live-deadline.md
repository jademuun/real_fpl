# 006: "Live" gameweek is wrong mid-gameweek, and fixtures lag

Status: todo   ·   Area: ingest + model   ·   Model tier: sonnet

## Goal
"Live" should be the first gameweek whose deadline is still ahead, not "last finished + 1".

## Context
Two linked bugs: (a) between a gameweek's deadline and its last match, `decision_gw` still
points at the locked gameweek; (b) `fixtures.finished` is only refreshed by the weekly `--all`,
so a played gameweek can look unplayed for days. Fix: store `events[].deadline_time` from the
bootstrap the snapshot already fetches (it's archived, so past values can be re-parsed), and
fetch `/fixtures/` in every `--snapshot` run (one cheap request). Takes effect only once merged
and deployed on the server; the laptop never fetches.

## Files to touch
- `src/real_fpl/sources/fpl.py`, `src/real_fpl/transform/seasons.py`, `src/real_fpl/db.py`
- `src/real_fpl/model/predictions.py` (choice of `decision_gw`)
- `tests/test_transforms.py`, `tests/test_model.py`, `tests/fixtures/` (sample if needed)

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] A test: deadline passed, matches unfinished -> live = next gameweek
- [ ] Raw responses still archived before parsing (invariant 2)

## Out of scope
- Running any fetch on the laptop; systemd unit changes
