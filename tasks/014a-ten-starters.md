# 014a: Keep line-ups that miss one starter

Status: review   ·   Area: ingest   ·   Model tier: built by the planner (small)

## Goal
Don't throw away a whole cup match because the API forgot one player.

## Context
The first full load (2026-12-15) stored 447 of 453 finished matches. Five were refused because the
API lists only 10 starters for one club, though 11 played: four times Liverpool without a
goalkeeper, once Bournemouth. (The sixth was an empty response; running the command again fixes it.)

Decision: accept **10 or 11** starters, with a warning for 10. Fewer than 10, more than 11, or no
line-up is still refused and retried. The missing player simply has no row, which readers would
take for "not in the squad", so the contract says how to recognise such a side:
`SUM(started) = 10`.

Also recorded from that load: the card codes are `Y` (yellow), `YR` (second yellow) and `R`
(straight red). 24 of 523 sides fell short of 990/1,320 minutes: 22 sending-offs and 2 players who
went off with no substitute left. The code handled all of them correctly.

## Files to touch
- `src/real_fpl/transform/cups.py`, `tests/test_cups.py`, `docs/contracts.md`, `PLAN.md`, this file

## Acceptance checks
- [x] `uv run pytest -q` passes
- [x] Tests: 10 starters stored with a warning, the other side unaffected; 9 or none refused;
      `YR` and `R` end a player's minutes without a warning, an unknown code still warns
- [x] The five real responses give rows for both clubs

## Out of scope
- Guessing who the missing player was
