# 011: Risers window 5 → 3 matches

Status: todo   ·   Area: ui   ·   Model tier: sonnet

## Goal
Catch a change in a player's role sooner: compare his club's **last 3** matches (was 5) with his
earlier matches this season. Human's decision, 2026-12-12.

## Context
`risers()` in `src/real_fpl/web/stats.py` has `WINDOW = 5` as a local constant with a
why-comment. Change it to 3 and update the comment: 3 reacts faster to a new starter, but is
noisier (one big game is a third of the window), which is accepted. Leave
`MIN_BASELINE_MATCHES = 4` and `MIN_MINUTES_PER90 = 180` unchanged: with 3 matches (max
270 min), 180 means at least two full games before per-90 deltas are shown. Update any page
text or template wording that says "5" / "last five" (grep `templates/risers.html` and the route).

## Files to touch
- `src/real_fpl/web/stats.py`, `src/real_fpl/web/templates/risers.html` (only if it names the window)
- `tests/test_stats.py` (only where a test depends on the window length)

## Acceptance checks
- [ ] `uv run pytest -q` passes; the planted bench-to-starter test still ranks him first
- [ ] `/risers` against the real DB (read-only, port 8012, then stop it) renders; report the
      new top 10 with Δ pts/match and minutes share before → after

## Out of scope
- Other thresholds, ranking method, anything outside the risers page
