# 016: Does training on 2022-23 and 2023-24 help? (an experiment)

Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-16)   ·   After: 015 (backfill done)

## Goal
Find out whether two older seasons make predictions better, and whether they should count for less.
**The rule for keeping them is fixed below, before any result is seen.** If it isn't met, nothing
ships and the result is written down.

## Context
- **Why it might help:** trained on a share of 2024-25's players and scored on 2025-26 (target
  without DC points, Poisson trees), MSE went 3.702 (25%) → 3.611 (50%) → 3.555 (100%). Still
  improving, by less each time.
- **Why it might not:** most of the remaining error is luck, and football and FPL's rules drift
  (bonus points, for example). Expect about 1% at best.
- **Only v2 models (004).** They predict points without DC points, which mean roughly the same in
  every season. v1 would learn from two more seasons without DC points and probably
  under-predict defenders again; it's reported for comparison, not judged.
- **Validation flatters extra data:** there the base has one training season, while the live model
  has two and a part. So the test season gets a veto (below).

## Step 1: the experiment
`scripts/experiment_seasons.py`: read-only (`db.connect(readonly=True)`), reusing `train.py`'s
functions and `load(conn, seasons=...)` from 015.

**Variants**, for scoring on 2025-26:

| Variant | Trained on | Weight per season, newest first |
|---|---|---|
| base | 2024-25 | 1 |
| plus1 | 2023-24, 2024-25 | 1, 1 |
| plus2 | 2022-23, 2023-24, 2024-25 | 1, 1, 1 |
| plus2_decay | the same three | 1, 0.5, 0.25 |

- The seasons and weights apply to every fitted part: the trees, P and S. Each variant chooses its
  own sizes and `k` as `train.py` does today.
- Weights are `sample_weight` in `fit`, `fit_played` and their wrappers; default None, which must
  give exactly today's models.
- **Report per variant:** n, RMSE, MSE, Poisson deviance and bias for `trees_v2` and `two_part_v2`,
  over all rows, per position, for regulars (the `minutes_l4 >= 60` group that `report()` already
  prints, not `evaluate.regular()`) and for horizon 0; log loss of P; and the same table for
  `trees_v1`.
- **Difference from base in MSE, with a 95% bootstrap interval that resamples players**, not rows
  (1,000 draws, fixed seed, the same draws for every variant): one player's rows are correlated, and
  resampling rows would make the interval far too narrow. The helper goes in `evaluate.py`; 003b
  uses it too.
- **A second opinion, reported but not part of the rule:** score on 2024-25, training on 2023-24
  alone against 2022-23 + 2023-24. Do extra seasons help there too, or was 2025-26 a lucky year?

**The rule.** A variant passes if, on validation (2025-26):
1. `trees_v2` MSE over all rows is lower than base, with the whole 95% interval below 0; and
2. `two_part_v2` MSE over all rows is not higher than base (to 3 decimals); and
3. no position's `trees_v2` bias is outside ±0.05, unless base's is too and the variant's is no worse.

If several pass, take the lowest `trees_v2` MSE. Equal to 3 decimals: the one with fewer seasons,
then the one without weights.

**The veto.** Score only the chosen variant and base, **once**, on 2026-27, both with 2025-26 added
as the newest season, at full weight (so decay becomes 1, 0.5, 0.25, 0.125). It's dropped if its
`trees_v2` MSE is higher with the whole 95% interval above 0. Otherwise the validation result
stands. If no variant passes validation, don't look at the test season at all. If the chosen variant is
vetoed, nothing ships: no second variant is tried, because the test season may be used only once.

**The veto is weak, and the write-up must say so** (decided with Erik 2026-12-16). 2026-27 has under
a third of 2025-26's rows, so a real but small harm would usually pass. "Not vetoed" is therefore not
evidence that the extra seasons help; the evidence is the validation result. We keep the rule because
"drop it if it's worse at all" would let luck reject a real gain of about 1%.

**Weights in the live refit** (fixed now, before any result). `train.run` refits on every known row,
including the season in progress. That season gets weight 1, and so does the newest *finished* one;
each older season halves. So today decay means 2026-27: 1, 2025-26: 1, 2024-25: 0.5, 2023-24: 0.25,
2022-23: 0.125. Why: the finished seasons then weigh exactly what the veto tested, and a season with
only a few matches doesn't push down the last full one.

**Then stop and report to the planner**, with the tables. Erik decides on step 2.

## Step 2: ship it (only if the rule is met and Erik says go)
- `SPLIT["train"]` gets the chosen seasons, with the weight rule beside it in `evaluate.py` (by age,
  as above, not a fixed number per season). v1 models keep 2024-25 as their oldest season and **must
  not change**: their seasons go in their own constant. `run` shares one `known` frame and one P
  between v1 and v2 today, so v1 and v3 each need their own.
- `scripts/diagnose_p.py` diagnoses v1's P, so it must use v1's constant too, also for its live
  refit. With the new `SPLIT` it would measure a different P without any error.
- The retrained pair gets new names, `trees_v3` and `two_part_v3` (each with `_avail`), written in
  place of the v2 pair: the same name must not mean two different models. Stored v2 rows stay.
- `trees_v1_avail` is still written last, so the UI doesn't change. Report v3 against
  `trees_v1_avail` on the test season; switching the UI is Erik's separate decision.

**If the rule isn't met:** merge the write-up and the bootstrap helper, not the script or the
weights. The data stays: 003b and 004a use it.

## Files to touch
- Step 1: `scripts/experiment_seasons.py` (new), `src/real_fpl/model/train.py` (weights),
  `src/real_fpl/model/evaluate.py` (bootstrap), `tests/test_model.py`, `docs/modelling.md` (new
  section "Older training seasons, 016")
- Step 2: `src/real_fpl/model/train.py`, `src/real_fpl/model/evaluate.py`,
  `src/real_fpl/model/__init__.py`, `src/real_fpl/cli.py` (season names in the printed headings),
  `scripts/diagnose_p.py`,
  `docs/contracts.md` (if it names versions), their tests

## Acceptance checks
Step 1:
- [ ] `uv run pytest -q` passes
- [ ] `uv run real-fpl train --no-write` gives the same report as before
- [ ] The script's base row equals `train`'s validation scores for `trees_v2` and `two_part_v2`
- [ ] Tests: the season weights reach every fit (trees, P and S), and None gives exactly today's
      models. With `min_samples_leaf=1`, weight 0 for a season equals leaving it out (up to
      rounding). Not at the default of 20: scikit-learn counts rows there, not weights, so weight-0
      rows still change the trees
- [ ] Tests: the bootstrap resamples players, gives the same result with the same seed, and gives an interval of exactly 0 when a
      model is compared with itself
- [ ] No training row is from the season being scored or a later one; the script asserts it
- [ ] The write-up has every table, n throughout, and the verdict on each line of the rule

Step 2:
- [ ] Live `pred_points` for every v1 version and both baselines are identical before and after
- [ ] The UI still shows `trees_v1_avail`

## Out of scope
- New features, including midweek (003b) and last-season (004a): one change at a time, or we
  can't tell which one helped
- A bigger model search; other weights than the ones above
- Switching the UI
