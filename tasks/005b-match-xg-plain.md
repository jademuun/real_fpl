# 005b: Expected xG per match from plain averages (an experiment)

Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-20)   ·   After: 005, 017 (done)

## Goal
Find out whether v3 really predicts better when it is told how much xG a club should create and
concede in this match, worked out from plain season averages. **The rule is fixed below, before any
result on 2026-27 is seen.** This task only runs the test: nothing is saved as a new version, and no
prediction, table or `train` output changes.

## Context
- **Where it comes from.** This is variant C of 005 (`docs/modelling.md`, "Schedule-adjusted ratings,
  005"). It was there for comparison only, but on 2025-26 it beat v3: `trees_v3` MSE -0.0220.
- **Why 2025-26 can't settle it.** We picked C because it won there. 2026-27 had no part in that: no
  model with these columns has been scored on it.
- **It may be luck.** In 005, adding two columns of random numbers to v3 moved the MSE by anything
  from -0.014 to +0.019 (six tries). The bootstrap doesn't see this: it keeps the fitted models fixed
  and only resamples rows. Hence the second condition of the rule.
- **"Can't tell" is the likely result.** 2026-27 has 25,766 rows so far, against 84,196 for 2025-26,
  and in 2025-26 the gain came only after GW12, while 84% of these rows are from deadlines up to
  GW12. Erik chose on 2026-12-20 to test now anyway.
- **GW16 on stays unseen** (016a needs it). Use only rows of 2026-27 with `decision_gw <= 15` and
  `gameweek <= 15`, for fitting and for scoring, fixed in the script, also if it's run again later.

## The columns
Worked out **in the script**, not in `model_rows`, so the shared database isn't touched. `mu` and
`home` come from `team_ratings`, joined on `season`, `team` and `t = decision_gw`; the rest are
existing `model_rows` columns. With `H` = `home` if `was_home` is 1, else `1 / home`:

    match_xg_for_plain     = team_xg_for_pm x opp_xg_against_pm / mu x H
    match_xg_against_plain = opp_xg_for_pm x team_xg_against_pm / mu / H

That is 005's formula (`git show 1112bdd:src/real_fpl/features/model_rows.py`) with the `mu`s
cancelled. No row of 2024-25 to 2026-27 lacks a rating or an average; assert that.

## The variants
All are `trees_v3` from `train.py`'s own functions (`fit_ex_dc`, `fit_played`, `dc_rate`, `trees_dc`),
with the variant's columns added to **every fitted part** (the trees and P):

| Variant | Columns added to v3 |
|---|---|
| base | none |
| **C** | the two above |
| random 1-100 | two columns of random numbers |

- **One set of settings for all:** Poisson loss, 200 trees, learning rate 0.05, `k` = 5, P of 200 trees.
  That is what `train` chose for v3 on 2025-26. Nothing is tuned, so the columns are the only
  difference.
- **The random columns look like C's, but know nothing** (005's recipe): one draw per club and match
  from a gamma distribution with shape 8 and mean 1.4. A row's "for" is its own club's draw and its
  "against" is the opponent's. Seeds 0-99, one per variant; the draws don't depend on row order.

## The two runs
1. **2025-26, to check the script** (fitted on 2024-25). Base must give MSE 3.8479 and C 3.8259 (4
   decimals; the planner got both with these settings on 2026-12-20). If not, stop: don't load
   2026-27. Also report where C falls among the 100 random variants here. It isn't judged.
2. **2026-27, the test**, once (fitted on 2024-25 + 2025-26, rows as limited above). **Base comes
   first:** the script asserts n = 25,766 and an MSE within 0.001 of 4.5695 (`trees_v3`, frozen, in
   017's tables) and stops before fitting C or any random variant if that fails. Not exact, because a
   database refresh can bring small corrections to this season: on 2026-12-20, after one, it was 4.5694.
   All variants must be fitted on the same loaded data.

Commit the code and tests before run 2, so the history shows that they came before the result.

## The rule (2026-27, all rows, MSE)

| Verdict | Condition |
|---|---|
| **pass** | C minus base has both 95% intervals wholly below 0, **and** C's MSE is below that of at least 95 of the 100 random variants |
| **drop** | C minus base has both 95% intervals wholly above 0, **and** C's MSE is above that of at least 95 of the 100 random variants |
| **can't tell** | anything else |

- The intervals are from `bootstrap_mse_diff`: by player (`opta_code`), and by match (`season` and
  `fpl_fixture_id` joined into one value), as in 005.
- **What follows.** Pass: Erik decides whether to save it in the background as v4; that is a new
  part of this spec. Drop: the idea is closed. Can't tell: don't ship, and look again after the season,
  after agreeing with 016a how GW16 on is shared. **That second look is judged only on rows not
  scored here** (`decision_gw` and `gameweek` from 16 on); GW2-15 is shown beside it. Otherwise C
  would get a second chance on matches we have already seen.

## The report
For 2025-26 and 2026-27, with n throughout:
1. MSE, RMSE, Poisson deviance and bias of base and C: all rows, per position, regulars
   (`minutes_l4 >= 60`), per horizon, and for `decision_gw` up to 12 and after.
2. C minus base with both intervals; the same for the last two groups.
3. The 100 random variants minus base: lowest, 5th, 50th and 95th percentile, highest, and how many
   C beats.
4. **Beside it, not judged** (2026-27 only):
   - the same difference with walk-forward: base and C refitted at every deadline GW2-15, with the
     rows of `walk_forward.training_rows`;
   - `two_part_v3` with and without C's columns (frozen), same settings.

If walk-forward or the two-part model points the other way, say so. The verdict doesn't change.

## Files to touch
- `scripts/experiment_match_xg.py` (new): read-only (`db.connect(readonly=True)`). Reuse
  `walk_forward.py`'s functions for the row limits and training rows; don't change that file
- `tests/test_experiment_match_xg.py` (new)
- `docs/modelling.md`: new section "Expected xG per match, 005b" at the end

If the verdict is "can't tell", the script and its tests stay for the second look. Otherwise remove
them at the end and name the commit that has them in the write-up.

## Running it
One variant takes about 2 s to fit on 2024-25 with 8 threads, roughly double with two seasons. Run the
random variants in parallel processes with limited threads, so that processes x threads stays at or
below the number of cores. Check first that nothing else heavy is running.

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Hand-worked test of both columns, for a home row and an away row; the two clubs of one match
      at the same deadline mirror each other (one's "for" is the other's "against")
- [ ] The columns at deadline t don't change when `team_ratings` rows of any other t change
- [ ] Random columns: same seed gives the same values whatever the row order; every player of a club
      in a match gets the same pair; the two clubs mirror each other; different seeds differ
- [ ] A test of the verdict function for each line of the rule, including: good intervals but only 94
      random variants beaten is "can't tell", and so is: bad intervals but worse than only 94
- [ ] Run 1 gives 3.8479 and 3.8259
- [ ] Run 2 checks base (n = 25,766, MSE within 0.001 of 4.5695) before any other fit, and a test shows that it stops
      when base is off
- [ ] The script asserts: no fit uses a row of the scored season (frozen) or of 2022-23 or 2023-24;
      no 2026-27 row above GW15 is fitted or scored
- [ ] `docs/modelling.md` only gains lines, and has the report and the verdict by the rule
- [ ] `git diff master --stat` shows only the files above and this spec

## Out of scope
- Saving a v4, new columns in `model_rows`, the app, the transfer advice
- Other formulas (last 6 matches, the ratings of 005, goals instead of xG) and tuning
- Scores with FPL's injury flag
- Switching the app from v1 to v3
