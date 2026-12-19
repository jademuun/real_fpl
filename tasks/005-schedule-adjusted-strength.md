# 005: Schedule-adjusted club ratings (an experiment)

Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-18)   ·   After: 003b (done)

## Goal
Rate every club's attack and defence while allowing for the opponents it has faced, carrying last
season's ratings over as a starting point, and test whether the models get better with them.
**The rule for keeping this is fixed below, before any result on 2025-26 is seen.** If it isn't met,
no model column ships and the result is written down.

## Context
- **The gap:** `team_*` and `opp_*` in `model_rows` are plain season-to-date and last-6 averages.
  A club that opened against City, Arsenal and Liverpool looks leaky even if it is average. The
  averages also reset every summer, so early-season rows rest on 1-3 matches.
- **First look** (2025-26 at GW5): a one-step adjustment lifted corr(early xG, full-season xG) from
  0.72 to 0.75. Small; the trees may already get part of it from the raw columns.
- **FPL's fixture difficulty and team strength are never used** (revised during the season; the
  stored values leak the future). See the docstring of `features/model_rows.py`.
- **Split** (`evaluate.SPLIT`): train 2024-25, validation 2025-26, test 2026-27. On the test season
  only `decision_gw <= 15` and `gameweek <= 15` may be scored: GW16 on is kept unseen for 016a.
- **Seasons for the ratings:** 2023-24 has full xG and is used only as the ratings' warm-up (its end
  ratings are 2024-25's starting point; no model trains on its rows). **2022-23 is never used, not
  even as a starting point:** 136 of its fixtures have zero xG (fake zeros, GW1-15).
- **Clubs across seasons** are matched on `teams.pl_team_id` (`fpl_team_id` is per season). Every
  season from 2023-24 on has exactly 3 clubs with no row in the season before (promoted).
- Decided with Erik 2026-12-18: carry last season over; one deciding comparison (B against base),
  A and C reported for learning only; bootstrap by match as well as by player; walk-forward
  validation is a separate idea, not part of this task.

## The ratings model
For side s in match m against opponent o:

    expected xG(s, m) = mu x att_s x def_o x (H if s is at home, else 1/H)

`att` > 1 means the club creates more xG than average against the same defences; `def` > 1 means it
concedes more than average against the same attacks. xG per side is the sum of its players'
`expected_goals` (as `team_match` already does). League matches only; cup and European matches are
out (no xG, and other leagues aren't on the same scale).

**Fitted at each deadline t of a season, on that season's settled league matches with
`gameweek < t`** (the same cut-off as `team_latest`). Nothing from gameweek t on may reach a rating.

**League level, from the same matches:** `mu` = mean xG per side, `H` = sqrt(mean home-side xG /
mean away-side xG). Both start from last season's final values and are pulled toward this season's
as matches come in, as if last season had contributed `K_LEAGUE = 100` sides of data:
`mu = (sum of xG this season + K_LEAGUE x mu_prev) / (sides this season + K_LEAGUE)`, and the same
for the two means inside `H` (50 home sides, 50 away sides). With no previous season (2023-24), use
this season's matches only; at a t with no matches yet, the ratings for that t are NULL.

**Club ratings: a Poisson fit with a prior, by fixed-point iteration** (start at the prior; stop when
no rating moves by more than 1e-6, at most 200 rounds):

    att_i <- (xG for_i + k x a0_i) / (sum over i's matches of mu x def_opp x H_side + k)
    def_j <- (xG against_j + k x d0_j) / (sum over j's matches of mu x att_opp x H_opp_side + k)

**Normalise once, after convergence:** divide all `att` by their geometric mean and all `def` by
theirs, so both average 1. The priors themselves are not rescaled. `k` is the prior's weight in
matches ("as if he had played k extra matches", like `dc_rate`).

**The prior (a0, d0):** last season's final rating (fitted on all its 38 gameweeks, with its own
prior), pulled toward 1: `a0 = 1 + rho x (a_end - 1)`. A promoted club gets the mean of the
previous season's 3 relegated clubs' `a_end`, `d_end`, pulled the same way. A club with no
`pl_team_id` is treated as promoted.

**Which seasons get ratings:** every season after 2022-23 that is in the data. A season whose
previous season isn't in the data, or is 2022-23, **starts cold**: all priors 1 (same k), and `mu`
and `H` from this season's matches only. In the real data that is 2023-24; in the test schema it is
the made-up season. Never hard-code a list of seasons.

**Choosing k and rho, on 2024-25 only** (the training season; validation stays unseen): for every
league match of 2024-25 with `gameweek >= 2`, predict each side's xG from the ratings at that
match's deadline, and score the Poisson deviance against the actual xG. Grid: `k` in
{2, 4, 6, 10, 15, 25}, `rho` in {0.5, 0.75, 1.0}. Take the lowest. Fix the pair as constants in the
code, with the grid's table in the write-up. Report next to it the same deviance for "plain"
predictions (C's formula below) as the reference.

## The columns
New in `model_rows`, DOUBLE PRECISION, ratings as of the row's `decision_gw` (`team` = the player's
club, `opp` = this row's opponent), NULL where the ratings for that t are NULL:

| tuple | columns | definition |
|---|---|---|
| `FEATURES_RATINGS` (A) | `team_att`, `team_def`, `opp_att`, `opp_def` | the ratings |
| `FEATURES_MATCH_XG` (B) | `match_xg_for`, `match_xg_against` | `mu x team_att x opp_def x H_side`, `mu x opp_att x team_def x H_opp_side`, with `H_side` = H if `was_home` else 1/H, `H_opp_side` = 1/`H_side` |
| `FEATURES_MATCH_XG_PLAIN` (C) | `match_xg_for_plain`, `match_xg_against_plain` | the same formula with `att = team_xg_for_pm / mu`, `def = team_xg_against_pm / mu` (and the same for the opponent): plain averages, the same `mu` and `H`, no schedule adjustment and no carry-over. NULL where an average is NULL |

B and C have the same shape and differ only in the club ratings inside, so B against C isolates the
adjustment plus the carry-over. All three tuples stay **out of** `FEATURES`, `FEATURES_EX_DC` and
`FEATURES_LAST`: v1, v2 and v3 must not change.

**Where the code goes:**
- `src/real_fpl/transform/ratings.py` (new): pure functions, no DB. Fitting one deadline (returns
  the ratings plus `mu`, `H`); running a whole season deadline by deadline; the season-to-season
  prior (incl. promoted clubs). DataFrames in, DataFrames out.
- `features/model_rows.py`: `team_match` gains `gameweek` and `is_home`. After the temp tables are
  built, read the matches into pandas, fit the ratings for 2023-24 onward (in season order, so each
  prior exists), and write them to a real table `team_ratings (season, t, team, pl_team_id, att,
  def, mu, home, n_matches)`, key `(season, t, team)`, in the same transaction as `model_rows`. The
  final `CREATE TABLE model_rows` joins it twice (club and opponent at `r.decision_gw`). Every
  existing column must stay identical.
- `team_ratings` is kept whatever the experiment's result: the idea "own fixture difficulty in the
  advice" (follow-up of 012c) will read it. Add it to `docs/contracts.md` first, as "derived, not yet
  read by the UI".

## Step 1: the experiment
`scripts/experiment_ratings.py`, read-only, reusing `train.py`. 003b's script is the pattern:
`git show 5343cf0:scripts/experiment_last_match.py`. Its check that the models use exactly their
feature tuples must allow the variant's columns.

| Variant | Columns added to the v3 models | Role |
|---|---|---|
| base | none (= `V3_EXTRA` only) | |
| A | `FEATURES_RATINGS` | for learning |
| **B** | `FEATURES_MATCH_XG` | **the only one that can ship** |
| C | `FEATURES_MATCH_XG_PLAIN` | for learning |

- A variant's columns go into **every fitted part** of v3: the trees, P and S (`extra = V3_EXTRA +
  variant columns`). Each variant picks its own sizes, loss and `k` (the DC one) on validation, as
  `train` does today.
- **Bootstrap.** Generalise `evaluate.bootstrap_mse_diff` to resample any cluster key (rename the
  first argument to `clusters`; existing callers keep working). Report every MSE difference with
  **two** intervals: by player (as before) and by match, key `(season, fpl_fixture_id)` of the
  predicted match. Why both: the new columns are the same for every player of a club in a match,
  and the two clubs' columns mirror each other (one's `match_xg_for` is the other's
  `match_xg_against`) and share one result, so those rows are wrong together, which the player
  bootstrap ignores.
- **Report per variant, on 2025-26:** n, RMSE, MSE, Poisson deviance and bias for `trees_v3` and
  `two_part_v3`, over all rows, per position, for regulars (`minutes_l4 >= 60`, as in
  `evaluate.groups()`), for each horizon (worked out in the script), and **for `decision_gw <= 12`
  and `> 12`**; P's log loss and AUC. MSE differences against base, and B against C, with both
  intervals.
- **Sanity, reported:** the top and bottom 5 clubs by `att` and by `def` at the end of 2025-26;
  `mu` and `H` per season; the k/rho grid.

**The rule.** B passes if, on 2025-26:
1. `trees_v3` MSE over all rows is below base, with **both** 95% intervals wholly below 0; and
2. `two_part_v3` MSE over all rows is not higher than base (to 3 decimals); and
3. for every position, the size of the `trees_v3` bias is at most 0.05, or at most 0.02 larger than
   base's (003b's limit).

A and C are reported with the same lines and a verdict, but **can't ship in this task**, whatever
their result. If C equals or beats B, write that down as a follow-up idea.

**The check on the test season.** Only if B passes: score B and base **once** on 2026-27, both
trained on 2024-25 + 2025-26 with the settings chosen on validation, on rows with `decision_gw <= 15`
and `gameweek <= 15` (fixed in the script): **a.** `trees_v3`, all those rows; **b.**
`trees_v3_avail`, horizon 0, deadlines with a snapshot from before them (list them), with the
difference without the flag on the same rows next to it. B is dropped if its MSE is higher in a or b
with either interval wholly above 0. If B doesn't pass validation, don't load the test season.

**Then stop and report to the planner**, with the tables. Erik decides on step 2 (most likely: v4 =
v3 + B, saved in the background like v3, the UI unchanged).

**If the rule isn't met:** remove the three tuples' columns from `model_rows` and their tests, and the
script. Keep `transform/ratings.py`, `team_ratings`, their tests and the write-up.

## Files to touch
- `docs/contracts.md` (first), `src/real_fpl/transform/ratings.py` (new),
  `src/real_fpl/features/model_rows.py`, `src/real_fpl/model/evaluate.py` (bootstrap clusters),
  `scripts/experiment_ratings.py` (new), `tests/test_ratings.py` (new), `tests/test_features.py`,
  `tests/test_model.py`, `docs/modelling.md` (new section "Schedule-adjusted ratings, 005")

## Acceptance checks
- [ ] `uv run pytest -q` passes, and `test_no_feature_sees_the_future` covers all three new tuples
      (it already rewrites xG and scores from gameweek t on)
- [ ] Show that this test fails when the ratings are fitted on `gameweek <= t`, then undo that
- [ ] `tests/test_ratings.py`, no DB: ratings at t don't change when every match from t on is
      changed; a club that only met strong attacks gets a better `def` than its raw xG against says;
      with symmetric data (every club equal) all ratings are 1 and `H` squared equals the home/away
      ratio;
      a very large `k` keeps ratings at the prior; a promoted club gets the relegated clubs' mean;
      the geometric means are 1
- [ ] **The carry-over can't leak**, in `tests/test_ratings.py`: run the whole season-to-season
      chain on two made-up seasons S and S+1; change S+1's matches from gameweek t on and assert
      that S+1's ratings, `mu` and `H` at t don't move; assert that S+1's priors equal S's final
      ratings pulled toward 1 (and `mu_prev`, `H_prev` S's final values), not anything from S+1
- [ ] On the leakage test's season, the new columns are not all NULL (so that test isn't passing
      on NULL = NULL)
- [ ] A hand-built 4-club season where B's and C's columns are worked out by hand
- [ ] Every existing `model_rows` column is identical before and after; `real-fpl train --no-write`
      gives the same report as before
- [ ] `bootstrap_mse_diff` with players as clusters gives the same numbers as before
- [ ] The script's base row equals `train`'s validation scores for `trees_v3` and `two_part_v3`
- [ ] The script asserts that no training row is from the season being scored or later, or from
      2022-23 or 2023-24; and that no 2026-27 row it scores has `decision_gw` or `gameweek` above 15
- [ ] `build-features` still runs in well under 15 s
- [ ] The write-up has every table, n throughout, both intervals, and the verdict on each line of
      the rule

## Out of scope
- Using the ratings in the transfer advice (the 012c follow-up); UI changes; switching to v4
- Ratings from goals or from cup/European matches; per-club home advantage; time-decay weights
- Walk-forward validation; snapshotting `model_rows` to a file; a bigger model search
