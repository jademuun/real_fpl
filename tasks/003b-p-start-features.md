# 003b: Tell the models about his last match (an experiment)

Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-16)   ·   After: 016 (done)

> **Result of step 1 (2026-12-16):** `last` passes the rule and is chosen; the streak adds too little.
> Check b, with FPL's flag, shows no gain (+0.0025 [-0.055, +0.061]), but is too small to tell.
> Erik's decision: do step 2 with `minutes_last` only, **saved in the background**: everything the
> app and the transfer advice show stays on v1 (changed the same day, see step 2).

## Goal
Give the models the minutes a player got in his last match, and how many matches in a row he has
started. **The rule for keeping this is fixed below, before any result on 2025-26 is seen.** If it
isn't met, nothing ships and the result is written down.

## Context
- **The gap:** the models know average minutes over the last 4 matches (`minutes_l4`), not their
  order. 90, 90, 90, 0 (just dropped or hurt) and 0, 90, 90, 90 (just back) look the same.
- **First look, 2026-12-16** (fixed sizes, trained on 2023-24, scored on 2024-25, so 2025-26 is still
  unseen for these columns). Change against the same model without them, 95% player bootstrap:

| Added | P(plays) log loss, `minutes_l4 > 0` | MSE of simple Poisson trees |
|---|---|---|
| `minutes_last` | -0.022 [-0.026, -0.019] | -0.036 [-0.061, -0.013] |
| `start_streak` | -0.006 [-0.009, -0.004] | -0.026 [-0.047, -0.007] |
| share of last 4 started | -0.001 [-0.003, 0.001] | +0.003 [-0.008, 0.014] |
| single missed matches | +0.001 [-0.001, 0.002] | +0.006 [-0.008, 0.019] |

- **What the streak adds on top of `minutes_last`** (same setup, v2-style models without the DC
  term): nothing for the trees (+0.002 [-0.013, 0.017]), but a gain for the two-part model
  (-0.018 [-0.032, -0.007]). That's why the choice between the variants looks at both models.
- **Left out, decided with Erik 2026-12-16:** the last two rows above, club rotation (no gain), and
  cup minutes, rest and age (P: -0.003 [-0.006, 0.000], and slightly worse for regulars). The cup
  data stays; 012c-a shows it in the transfer advice.
- **Training season:** 2024-25 only. 016 tried adding 2023-24 and it failed its rule.
- **Main doubt:** a player who missed his last match is often injured, and FPL's flag already lowers
  his live prediction. Part of the gain may therefore disappear in the `_avail` versions. Validation
  has no flags, so only the test season can show this (step 1, "The check on the test season").

## The columns
New in `model_rows`, DOUBLE PRECISION, from `player_running` (settled league matches, as-of match
included, so they follow the same cut-off as every other feature):
- `minutes_last`: his minutes in the as-of match.
- `start_streak`: league matches in a row he started, ending at the as-of match. 0 if he didn't
  start it. Matches he wasn't listed for have no row and don't break the streak.

They go in a new tuple `FEATURES_LAST`, **not** in `FEATURES` or `FEATURES_EX_DC`: v1 and v2 must not
change. The leakage test covers the new tuple.

## Step 1: the experiment
`scripts/experiment_last_match.py`, read-only, reusing `train.py`. 016's script is the pattern; it
was deleted, so read it with `git show 3d7e97d:scripts/experiment_seasons.py`. Its check that the v2
models use exactly `FEATURES_EX_DC` must also allow the variant's own columns.

| Variant | Columns added to the v2 models |
|---|---|
| base | none |
| last | `minutes_last` |
| last+streak | `minutes_last`, `start_streak` |

- A variant's columns go into **every fitted part** of v2: the trees, P and S. Each variant picks
  its own sizes, loss and `k` on validation, as `train` does today.
- **Report per variant, on 2025-26:** n, RMSE, MSE, Poisson deviance and bias for `trees_v2` and
  `two_part_v2`, over all rows, per position, for regulars (`minutes_l4 >= 60`, as in
  `evaluate.groups()`, not `regular()`) and for each horizon; P's log loss and AUC over all rows and
  where `minutes_l4 > 0`. Differences in MSE use 016's `bootstrap_mse_diff`. Work out horizons 1 and
  2 in the script: adding them to `groups()` would change `train`'s report.
- **Reported, not judged:** the change in each position's `trees_v2` bias from base with a 95%
  interval from the same player bootstrap (about 95 forwards and 95 goalkeepers, so luck alone can
  move theirs by more than 0.02), and the bias per position for `decision_gw` up to 19 and after
  (base's MID bias goes from +0.013 to +0.073).
- **For step 2's switch from v1**, not judged: the same table for `two_part_v1`, and "points if he
  plays" scored alone on rows with `actual_minutes > 0` (n, MSE, bias, per position), for v1 and for
  each variant. For the variants that is S without DC points + expected DC points.

**The rule.** A variant passes if, on 2025-26:
1. `trees_v2` MSE over all rows is below base, with the whole 95% interval below 0; and
2. `two_part_v2` MSE over all rows is not higher than base (to 3 decimals); and
3. for every position, the size of the `trees_v2` bias is at most 0.05, or at most 0.02 larger than
   base's. (Base's MID bias is already +0.044, so a flat 0.05 limit would let a tiny shift decide.)
   This is looser than 016's limit and was set after 016's result, but before any 003b result on
   2025-26. 016's variant would fail it too (+0.078 against 0.064). The write-up must say so.

Choose `last` if it passes. Choose `last+streak` instead if it passes and either `last` fails, or,
compared with `last`, its MSE is lower with the whole interval below 0 for `trees_v2` **or**
`two_part_v2`, and not higher with the whole interval above 0 for the other.

**The check on the test season.** Only for the chosen variant: score it and base **once** on 2026-27,
both trained on 2024-25 + 2025-26 with the settings chosen on validation. **Use only rows with
`decision_gw <= 15` and `gameweek <= 15`, fixed in the script**, also if it's run again later: the
matches from GW16 on are kept unseen for 016a (a second try at training on 2023-24).
- **a.** `trees_v2`, all those rows.
- **b.** `trees_v2_avail`, horizon 0, only deadlines with a snapshot from before them (GW4 and
  GW12-15; list the ones used).

The variant is dropped if its MSE is higher in a or b with the whole interval above 0. For b, also
print the difference without the flag on the same rows: that shows how much of the gain the flag
already covered. **If b's difference is 0 or above, say so first in the write-up.** b is only about
3,300 rows, so it can rule out clear harm but can't prove a gain.

If no variant passes validation, don't load the test season.

**Then stop and report to the planner**, with the tables. Erik decides on step 2.

## Step 2: ship it (approved by Erik 2026-12-16)
- **`minutes_last` only.** Remove `start_streak` from `model_rows`, `FEATURES_LAST` and the tests.
  Delete `scripts/experiment_last_match.py`, which needs both columns; `docs/modelling.md` then
  points to `git show 5343cf0:scripts/experiment_last_match.py`. Keep the write-up.
- `minutes_last` goes into every fitted part of v3: the trees, P and S. v1 keeps its own P and S
  without it, so `run` needs two P models.
- The pair is written as `trees_v3` and `two_part_v3`, each with `_avail`, in place of the v2 pair.
  Stored v2 rows stay. v1 doesn't change, and `trees_v1_avail` is still written last.
- `two_part_v3` and its `_avail` fill `pred_points_if_plays` with S without DC points + expected DC
  points if he plays, so that P = `pred_points / pred_points_if_plays` holds.
- **"If he plays" and the transfer advice's P stay on `two_part_v1_avail`.** The first build moved
  them to v3 while the main points stayed on v1. The two models disagree about who plays, so the
  advice paired v1's high points with v3's low P, and bench cover then rewarded a player for being
  unlikely to play (Davis -> Ajer went from +2.00 to +3.17). "If he plays" also fell below the main
  prediction by more than 0.25 in 23 cases instead of 9. If v3 is adopted, the main points, "if he
  plays" and P must all move together.
- Report `trees_v3_avail` against `trees_v1_avail`, and `two_part_v3_avail` against
  `two_part_v1_avail`, on the test season. **The UI's main prediction
  only improves if it is switched to v3, and that is Erik's separate decision.**

**If the rule isn't met:** remove the columns, `FEATURES_LAST`, their tests and the script. Merge only
the write-up.

## Files to touch
- Step 1: `src/real_fpl/features/model_rows.py`, `src/real_fpl/model/train.py` (the fit functions
  take extra columns; default none), `scripts/experiment_last_match.py` (new),
  `tests/test_features.py`, `tests/test_model.py`, `docs/modelling.md` (new section "The last
  match, 003b")
- Step 2: `docs/contracts.md` (first), `src/real_fpl/model/train.py`,
  `src/real_fpl/model/__init__.py`, `src/real_fpl/web/queries.py`,
  `src/real_fpl/web/templates/`, `src/real_fpl/cli.py`, `src/real_fpl/transform/transfers.py`
  (comment), `CLAUDE.md` ("a model reads only `FEATURES`"), and their tests

## Acceptance checks
Step 1:
- [ ] `uv run pytest -q` passes, and `test_no_feature_sees_the_future` covers `FEATURES_LAST`. **The
      test must also rewrite the future differently:** it sets `minutes = 90, starts = 1`, which is
      what most of its sample matches already have, so it would miss a leak in these columns. Use
      `minutes = 45, starts = 1 - starts`
- [ ] Show that this test fails for each new column when it is read one match too late, then undo that
- [ ] Hand-computed tests: a streak broken by a substitute appearance and by 0 minutes; a first
      match; a double gameweek; an unsettled match in between; horizons 0-2 share the same values
- [ ] Every existing `model_rows` column is identical before and after
- [ ] `uv run real-fpl train --no-write` gives the same report as before
- [ ] The script's base row equals `train`'s validation scores for `trees_v2` and `two_part_v2`
- [ ] The script asserts that no training row is from the season being scored or later, or from
      2022-23
- [ ] The script asserts that no 2026-27 row it scores has `decision_gw` or `gameweek` above 15
- [ ] The write-up has every table, n throughout, and the verdict on each line of the rule

Step 2:
- [ ] Live `pred_points` of every v1 version and both baselines are identical before and after
- [ ] P from `two_part_v3_avail` equals the classifier's P x the flag factor
- [ ] The UI still shows `trees_v1_avail` as the main prediction, and "if he plays" from
      `two_part_v1_avail`. Nothing in the UI or the transfer advice reads a v3 version
- [ ] `train`'s validation scores for `trees_v3` and `two_part_v3` equal step 1's scores for `last`
- [ ] For the live deadline, "if he plays" and the output of `real-fpl transfers --free 1` are the
      same as before this task (apart from the run time)

## Out of scope
- Cup minutes, rest, age and club rotation; training on 2023-24; a bigger model search
- Minutes as a target; learning from the injury flag; switching the UI
