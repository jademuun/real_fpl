# 004: Fix DEF under-prediction by predicting DC points separately

Status: review   ·   Area: model   ·   Model tier: sonnet   ·   After: 008

## Goal
Defenders are under-predicted on validation (bias about -0.19; other positions within ±0.05).
Defensive-contribution (DC) points began in 2025-26, so 2024-25 teaches the model a points level
that no longer exists. Predict points *without* DC, then add expected DC points on top.

## Context
Re-planned 2026-12-15. The file keeps its old name so links work; last-season features were
taken out (see Out of scope).

Why not a rules-era column or season weights: validation trains on 2024-25 alone. An era column
is constant there and weighting one season changes nothing, so we could only judge either on the
test season, which must not be used for choices.

Decisions:
1. **Split the target.** `points_ex_dc = points - dc_points`, where `dc_points` is 2 when he
   reached his position's threshold (`DC_THRESHOLD`, as fixed by 008) and otherwise 0, including
   all of 2024-25. NULL exactly when `points` is NULL. Both are target-side columns in
   `model_rows`: never features.
2. **Split the features too.** `points_pm` and `points_l4` contain DC points from 2025-26 on.
   Left alone, a model trained on 2024-25 would read them as a higher level and over-predict.
   Add `points_ex_dc_pm` and `points_ex_dc_l4`. Keep the old two: the baselines use them.
3. **A second feature list**, `FEATURES_EX_DC`: `FEATURES` with those two swapped in and without
   `dc_hit_rate` (it feeds step 4 instead). v1 models keep `FEATURES` and must not change.
4. **Expected DC points are a formula, not a trained model** (2024-25 has nothing to train on):
   `rate = (hits + K * prior) / (chances + K)`, then `exp_dc = 2 * P(plays) * rate`.
   - `hits`/`chances`: his DC hits and appearances this season as of `asof_fixture_id`.
   - `prior`: hit share of all appearances in his position this season in gameweeks before
     `decision_gw`. The shrinkage stops one lucky match in GW1 from reading as 100%.
   - `K` in (5, 10, 20), chosen on validation by RMSE of the final prediction.
   - GKP, and seasons without the stat: `exp_dc = 0`.
   - `P(plays)` is the existing classifier, unchanged.
5. **New versions next to v1.** Trees: `trees_ex_dc + exp_dc`. Two-part:
   `P * (S_ex_dc + 2 * rate)`. Names `trees_v2`, `two_part_v2`, each with `_avail` (flag applied
   to the whole prediction, as in v1). GRID and size are chosen as today, on the summed
   prediction against real `points`.
6. **The UI must not change yet.** It shows the newest `model_version`, so write all v2 versions
   before `trees_v1_avail`. Erik decides on switching from the report.

## Files to touch
- `src/real_fpl/features/model_rows.py`
- `src/real_fpl/model/train.py`
- `src/real_fpl/cli.py` (only the `train` command's printing)
- `docs/modelling.md` (the target split and why)
- `tests/test_features.py`, `tests/test_model.py`
- `PLAN.md` (only this task's status line)

## Acceptance checks
- [ ] `uv run pytest -q` passes. `test_no_feature_sees_the_future` also covers `FEATURES_EX_DC`
      and the inputs of `rate` (hits, chances, prior)
- [ ] Tests: `points_ex_dc + dc_points = points` on every known row; `dc_points` is 0 for all of
      2024-25; with no appearances `rate` equals the prior; `exp_dc` is 0 for GKP
- [ ] `trees_v1` and `two_part_v1` scores are the same before and after
- [ ] PR shows v1 vs v2 on validation and test: bias and RMSE per position, plus "all"
- [ ] Report whether v2 meets the goal on validation: DEF bias closer to 0, no other position
      outside ±0.05, overall RMSE no worse than v1. If it doesn't, say so; don't tune further

## Out of scope
- Last-season features: `tasks/004a-last-season-features.md`, for later
- Backfilling 2023-24
- Other rule changes between seasons (e.g. how bonus points are worked out)
- Switching the UI to v2
