# 002: Target players for the best-fixture clubs

Status: todo   ·   Area: ui   ·   Model tier: sonnet

## Goal
On `/best-fixtures`, recommend which players to buy from the 3 clubs with the best upcoming
fixtures, using agreed metrics.

## Context
Candidate metrics (agree in the PR): z vs price baseline, nailed minutes, recent xGI/90,
predicted points for the next gameweeks, price, ownership, injury flag. Code computes the numbers
and the shortlist. A later task adds an LLM that only chooses and explains, returning JSON that
code validates; do not build that here.

## Files to touch
- `src/real_fpl/web/stats.py`, `src/real_fpl/web/queries.py`, `src/real_fpl/web/app.py`
- `src/real_fpl/web/templates/best_fixtures.html`
- `tests/test_stats.py`, `tests/test_web.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] The shortlist excludes players flagged unavailable (status `u`/`i` with 0% chance)
- [ ] `/best-fixtures` shows up to N players per top-3 club with the metrics as columns

## Out of scope
- The LLM call, API keys, any network access from the web app
