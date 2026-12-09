# 001: "Risers" page: players whose output just changed

Status: todo   ·   Area: ui   ·   Model tier: sonnet

## Goal
Spot a player whose output jumped (bench to 90 minutes, pts/90 or xGI/90 up) before his price
rises, so he can be bought early.

## Context
Compare each player's last ~5 club matches with his own earlier baseline this season on minutes
share, pts/90 and xGI/90. Rank by the size of the change; show price, `cost_change_event` and net
transfers from the latest snapshot ("has the market noticed?"). Reads the DB read-only.
Defaults chosen by the planner (2026-12-09); keep them unless the data shows they fail, and
say in the final report if you think one is wrong:
- **Window**: the player's club's last 5 matches. **Baseline**: the club's earlier matches this
  season; need at least 4 of them, else the player is left out.
- **Minutes share** = his minutes / (90 × club matches) in each period, so missed matches count.
- **pts/90 and xGI/90** changes only when he has ≥ 180 minutes in *both* periods (one good game
  isn't a change); otherwise show "–". Minutes-share change is always shown.
- **Ranking**: by the change in points per club match (window minus baseline). It captures both
  bench-to-starter (appearance points) and better output. Players with 0 minutes in the window
  are excluded. Show the three deltas as columns next to it.
- Keep the thresholds as named constants at the top of the function, with a why-comment.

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
