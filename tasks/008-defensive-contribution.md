# 008: Forwards can earn defensive-contribution points

Status: review   ·   Area: model   ·   Model tier: haiku

## Goal
`dc_hit_rate` (share of a player's appearances that earned the 2 defensive-contribution points)
treats forwards as unable to earn them. They can, at 12 like midfielders. Fix the rule, because
004 builds expected DC points on it.

## Context
Re-scoped 2026-12-15: the position-aware feature itself already exists (`DC_THRESHOLD` and
`dc_hit` in `features/model_rows.py`); only the forward rule is wrong.

- Rule: DEF 10 (clearances, blocks, interceptions, tackles); MID **and FWD** 12 (the same plus
  recoveries); GKP never. The stat and the points both start in 2025-26.
- Evidence (`player_gw`, 2025-26 and 2026-27 to GW15): subtracting every other scoring item from
  `total_points` leaves exactly 2 for all 10 forward appearances with 12 or more, and 0 for the
  1,940 below. The same check is exact for DEF at 10 and MID at 12.
- Expect almost no change in the scores: 10 hits are rare. This is about correctness.

## Files to touch
- `src/real_fpl/features/model_rows.py`: `DC_THRESHOLD`, the `dc_hit` CASE, both comments that
  say FWD can't score
- `src/real_fpl/db.py`: comment at `player_gw.defensive_contribution` giving the rule above
- `tests/test_features.py`
- `PLAN.md` (only this task's status line)

## Acceptance checks
- [ ] `uv run pytest -q` passes, incl. `test_no_feature_sees_the_future`
- [ ] Tests: a FWD with 11 gets 0.0 (today NULL) and with 12 gets 1.0; a DEF with 10 gets 1.0;
      a GKP gets NULL; a season where the stat wasn't measured gets NULL
- [ ] `uv run real-fpl build-features`, then `uv run real-fpl train`: validation table unchanged
      (2024-25 has no DC data, so that step can't use the column); paste the test "all" rows
      before and after

## Out of scope
- Changing the stored raw column
- Predicting DC points separately (004)
