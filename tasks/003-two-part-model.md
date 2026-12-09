# 003: Two-part model: P(plays) x points-if-played

Status: review   ·   Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-09)

## Goal
Most rows are 0 because the player didn't play. Model "will he play?" separately from "how good
when he plays?", multiply the two, and check whether that beats `trees_v1` / `trees_v1_avail`.

## Context
Read `docs/modelling.md` and `src/real_fpl/model/train.py` first; reuse its `fit`/`predict`
patterns (non-null `cols`, `early_stopping=False`, `random_state=0`, clip below 0).

Data (model_rows, known points): ~58% of rows are 0 minutes, and those score **exactly 0**;
1–59 min average ~1.2 pts, 60+ ~3.6.

Decisions (made with the human; don't revisit):
1. **played = `actual_minutes > 0`.** Then E[points] = P(played) × E[points | played] exactly.
   `actual_minutes` is the *target side*: use it only to build the labels, never as a feature.
2. **P(plays)**: `HistGradientBoostingClassifier` on `FEATURES`, `loss="log_loss"`,
   `learning_rate=0.05`, `max_iter` in (200, 500) chosen on validation by log loss.
3. **Points-if-played (S)**: `HistGradientBoostingRegressor` trained only on rows with
   `actual_minutes > 0`, over the existing `GRID`. Choose the GRID entry on validation by the
   RMSE of the **product** P × S over all rows (that's what we use), with P from step 2.
4. **Injury flag, try both** (the flag can't be learned: training seasons have no snapshots):
   - `two_part_v1_avail`: P_adj = P × chance/100 (via `availability.factor`; mathematically
     the same as today's rule applied to the product).
   - `two_part_v1_cap`: P_adj = min(P, chance/100) where the flag applies (same
     horizon/`GONE` rule as `availability.factor`), P unchanged elsewhere. Add this as a
     function in `availability.py` next to `factor`, with a docstring saying why it exists.
   Both are scored on the test season; the report decides, no extra tuning.
5. **The UI must not change.** Write live predictions for `two_part_v1` and
   `two_part_v1_avail` *before* `trees_v1_avail`, so `trees_v1_avail` stays the newest
   `model_version`. `two_part_v1_cap` appears in the test report only, not in `predictions`.
6. Calibration matters because P is multiplied: also print, for validation and test, the
   classifier's log loss and a 10-bucket table (mean predicted P vs actual share played).

## Files to touch
- `src/real_fpl/model/train.py`, `src/real_fpl/model/availability.py`
- `src/real_fpl/model/evaluate.py` (only to add log loss + calibration helpers)
- `src/real_fpl/cli.py` (only the `train` command's printing)
- `tests/test_model.py`
- `PLAN.md` (only this task's status line)

## Acceptance checks
- [ ] `uv run pytest -q` passes, incl. `test_no_feature_sees_the_future`
- [ ] New tests: P is in [0, 1]; the cap never exceeds chance/100 where the flag applies and
      leaves other rows unchanged; the two-part prediction is ≥ 0 and equals P × S
- [ ] `uv run real-fpl train` (DB via `REAL_FPL_DB`) prints validation and test tables with
      `two_part_v1` next to `trees_v1`, and `two_part_v1_avail` / `two_part_v1_cap` next to
      `trees_v1_avail` on test, plus the calibration tables. Paste the "all", "regulars" and
      "flagged" rows of the test table into the final report.
- [ ] `SELECT model_version, MAX(created_at) FROM predictions GROUP BY 1 ORDER BY 2` shows
      `trees_v1_avail` last; `two_part_v1` and `two_part_v1_avail` present for the live
      deadline. Contract unchanged.
- [ ] `train` still finishes in under ~90 s (say how long it took).

## Out of scope
- A three-part model (0 / 1–59 / 60+ min): a later item in `PLAN.md`.
- Writing "expected points if fit" for the UI (needs a `docs/contracts.md` change): later.
- Making the two-part model the UI default; new features (004, 005, 007); any UI change.
