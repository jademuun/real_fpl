# 001: "Risers" page: players whose output just changed

Status: todo   ·   Area: ui   ·   Model tier: sonnet

## Goal
Spot a player whose output jumped (bench to 90 minutes, pts/90 or xGI/90 up) before his price
rises, so he can be bought early.

## Context
Compare each player's last ~5 club matches with his own earlier baseline this season on minutes
share, pts/90 and xGI/90. Rank by the size of the change; show price, `cost_change_event` and net
transfers from the latest snapshot ("has the market noticed?"). Reads the DB read-only.
Open questions to settle in the PR description, not silently: window length, minimum minutes so
one good game isn't a "change", ranking (z of the change vs the player's own variance?).

## Files to touch
- `src/real_fpl/web/stats.py` (the calculation, pure function)
- `src/real_fpl/web/queries.py`, `src/real_fpl/web/app.py` (route `/risers`)
- `src/real_fpl/web/templates/risers.html`, `templates/base.html` (nav link)
- `tests/test_stats.py`, `tests/test_web.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] A unit test with a planted bench-to-starter player ranks him first
- [ ] `/risers` renders against the real DB and with no DB ("data refreshing")

## Out of scope
- Price-change prediction (separate, later)
- Any change to `features/` or `model/`
