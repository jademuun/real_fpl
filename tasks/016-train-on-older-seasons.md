# 016: Does training on 2023-24 help? (an experiment)

Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-16)   ·   After: 015 (done)

> **Result (2026-12-16): not shipped.** Better overall (MSE -1.1%), but the midfielders' bias went from
> +0.044 to +0.078, past the limit of 0.05. 2026-27 was not looked at, so it's still unseen for a later
> test with a new rule (016a on the board). Step 2 was not built. Details: `docs/modelling.md`.

## Goal
Find out whether one older season makes predictions better. **The rule for keeping it is fixed
below, before any result is seen.** If it isn't met, nothing ships and the result is written down.

## Context
- **Why not 2022-23 too** (decided with Erik 2026-12-16): its starts and xG are stored as 0 for
  GW1-15 but are really unknown, and the look-back features carry that through the whole season. The
  season weights went with it: with one added season there's little left to weigh.
- **Why it might help:** trained on a share of 2024-25's players and scored on 2025-26 (target
  without DC points, Poisson trees), MSE went 3.702 (25%) → 3.611 (50%) → 3.555 (100%). Still
  improving, by less each time.
- **Why it might not:** most of the remaining error is luck, and football and FPL's rules drift
  (bonus points, for example). Expect about 1% at best.
- **Only v2 models (004).** They predict points without DC points, which mean roughly the same in
  every season. v1 would learn from another season without DC points and probably under-predict
  defenders again; it's reported for comparison, not judged.
- **Validation flatters extra data:** there the base has one training season, while the live model
  has two and a part. So the test season gets a veto (below).

## Step 1: the experiment
`scripts/experiment_seasons.py`: read-only (`db.connect(readonly=True)`), reusing `train.py`'s
functions and `load(conn, seasons=...)` from 015.

| Variant | Trained on, to be scored on 2025-26 |
|---|---|
| base | 2024-25 |
| plus1 | 2023-24, 2024-25 |

- The seasons apply to every fitted part: the trees, P and S. Each variant chooses its own sizes
  and `k` as `train.py` does today.
- **Report per variant:** n, RMSE, MSE, Poisson deviance and bias for `trees_v2` and `two_part_v2`,
  over all rows, per position, for regulars (the `minutes_l4 >= 60` group that `report()` already
  prints, not `evaluate.regular()`) and for horizon 0; log loss of P; and the same table for
  `trees_v1`.
- **Difference from base in MSE, with a 95% bootstrap interval that resamples players**, not rows
  (1,000 draws, fixed seed): one player's rows are correlated, and resampling rows would make the
  interval far too narrow. The helper goes in `evaluate.py`; 003b uses it too.

**The rule.** plus1 passes if, on validation (2025-26):
1. `trees_v2` MSE over all rows is lower than base, with the whole 95% interval below 0; and
2. `two_part_v2` MSE over all rows is not higher than base (to 3 decimals); and
3. no position's `trees_v2` bias is outside ±0.05, unless base's is too and plus1's is no worse.

**The veto.** Only if plus1 passes: score it and base, **once**, on 2026-27, both with 2025-26 added
to their training seasons and the sizes and `k` chosen on validation. plus1 is dropped, and nothing
ships, if its `trees_v2` MSE is higher with the whole 95% interval above 0. Otherwise the validation
result stands. If plus1 fails validation, don't look at the test season at all.

**The veto is weak, and the write-up must say so** (decided with Erik 2026-12-16). 2026-27 has under
a third of 2025-26's rows, so a real but small harm would usually pass. "Not vetoed" is therefore not
evidence that the extra season helps; the evidence is the validation result. We keep the rule because
"drop it if it's worse at all" would let luck reject a real gain of about 1%.

**Then stop and report to the planner**, with the tables. Erik decides on step 2.

## Step 2: ship it (only if the rule is met and Erik says go)
- `SPLIT["train"]` becomes 2023-24 and 2024-25. v1 models keep 2024-25 as their oldest season and
  **must not change**: their seasons go in their own constant. `run` shares one `known` frame and one
  P between v1 and v2 today, so v1 and v3 each need their own.
- `scripts/diagnose_p.py` diagnoses v1's P, so it must use v1's constant too, also for its live
  refit. With the new `SPLIT` it would measure a different P without any error.
- The retrained pair gets new names, `trees_v3` and `two_part_v3` (each with `_avail`), written in
  place of the v2 pair: the same name must not mean two different models. Stored v2 rows stay.
- `trees_v1_avail` is still written last, so the UI doesn't change. Report v3 against
  `trees_v1_avail` on the test season; switching the UI is Erik's separate decision.

**If the rule isn't met:** merge the write-up and the bootstrap helper, not the script. The data
stays: 003b and 004a use it.

## Files to touch
- Step 1: `scripts/experiment_seasons.py` (new), `src/real_fpl/model/evaluate.py` (bootstrap),
  `tests/test_model.py`, `docs/modelling.md` (new section "Older training seasons, 016")
- Step 2: `src/real_fpl/model/train.py`, `src/real_fpl/model/evaluate.py`,
  `src/real_fpl/model/__init__.py`, `src/real_fpl/cli.py` (season names in the printed headings),
  `scripts/diagnose_p.py`, `docs/contracts.md` (if it names versions), their tests

## Acceptance checks
Step 1:
- [ ] `uv run pytest -q` passes
- [ ] `uv run real-fpl train --no-write` gives the same report as before
- [ ] The script's base row equals `train`'s validation scores for `trees_v2` and `two_part_v2`
- [ ] Tests: the bootstrap resamples players, gives the same result with the same seed, and gives an
      interval of exactly 0 when a model is compared with itself
- [ ] No training row is from the season being scored, a later one, or 2022-23; the script asserts it
- [ ] **DC stays separate:** the script asserts that 2023-24 and 2024-25 contain no DC points
      (`points_ex_dc` equals `points`, `dc_hits` is 0), and that the v2 trees and S are trained on
      `points_ex_dc` with `FEATURES_EX_DC`. Expected DC points come only from `dc_rate` of the season
      being scored
- [ ] The write-up has every table, n throughout, and the verdict on each line of the rule

Step 2:
- [ ] Live `pred_points` for every v1 version and both baselines are identical before and after
- [ ] The UI still shows `trees_v1_avail`

## Out of scope
- New features, including midweek (003b) and last-season (004a): one change at a time, or we
  can't tell which one helped
- A bigger model search, season weights, and repairing or using 2022-23
- Switching the UI
