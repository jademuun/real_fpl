# Modelling decisions

Moved out of CLAUDE.md on 2026-12-09 (the short version stays there).

Decided 2026-11-27: the target is **FPL points per match, for each of the player's fixtures in the
next 3 gameweeks, predicted separately** (not one summed number). Features are as of before GW t
for all three; a `horizon` column (0/1/2) says how far ahead the match is. A 3-GW total, if
needed, is the sum of the per-match predictions. A double gameweek = two rows sharing one
`gameweek`; a blank gameweek = no training row (it shows as 0 only in per-gameweek summaries).
`points` (the target) is whole actual points; `pred_points` is stored at full precision and only
*displayed* to one decimal. Built by `real-fpl build-features` into `target_rows`
(`src/real_fpl/features/target.py`); derived tables are rebuilt from scratch, never upserted.
Features live in `model_rows` (`features/model_rows.py`): every one is measured as of
`asof_fixture_id`, the club's last match before the deadline. A model reads only the columns in
`FEATURES`, never `points`/`actual_minutes`. Any new feature must keep
`test_no_feature_sees_the_future` passing. Compare models on squared error or Poisson deviance,
not MAE: MAE rewards the median, and most rows are 0. The model ladder is
baselines (last-4 average, FPL's `xP`), then a Tweedie/Poisson GLM, then gradient-boosted trees,
each evaluated on a **season-based split, never random**. Ranking and transfer decisions are a
later Part 2.


## P(plays) calibration, 003a

Question: is the two-part model's P (the chance a player gets any minutes) too low for regular
starters? Measured on the validation season (2025-26, classifier fitted on 2024-25) and the test
season (2026-27 so far, fitted on both earlier seasons). Items 1-3 are printed on every
`uv run real-fpl train`; items 4-6 come from `uv run python scripts/diagnose_p.py` (read-only).
Nothing was changed: the live predictions before and after the run are identical.

**Definitions.** A *regular* is `minutes_l4 >= 75 and start_rate >= 0.8` (features only, so no
peeking at the outcome). A *strict regular* is `start_rate >= 0.95 and minutes_l4 >= 85`.
"Actual" is the share of rows where he got more than 0 minutes. Rows whose outcome is not known
yet are dropped.

**Read the n with care.** n counts rows, not independent events: one player's match appears up
to 3 times (horizons 0/1/2) and one player's rows are correlated, so the real sample is smaller.
Do not read meaning into gaps of a point or so, or into any bin with fewer than a few hundred
rows. Two questions are kept apart: *bias* (is the mean P right for the group?) and
*separation* (can P tell near-certain starters from ordinary regulars?).

### Short answer

For regulars as a group P is **not too low**. On validation it is slightly *high* (0.918 against
0.908 actual, +1.1 points); on test it is slightly *low* (0.906 against 0.916, -1.0 point; strict
regulars 0.914 against 0.933, -1.9 points). The sign flips between seasons and the sizes are
small, so this is a small and unstable bias, not the 0.84-vs-1.0 gap the evidence players
suggested. What P does poorly is **separation**: within the regulars it hardly tells who will
play (AUC 0.59 validation, 0.65 test), and it almost never goes above 0.97. The five players in
the spec are mostly rows where P is 0.84-0.90 while regulars actually play about 91% of the
time, which is what the model says for a typical regular. Playing ~91% of the time also means a
regular misses a match about 1 time in 11 for reasons (rotation, knocks, suspension) the
features cannot see.

### 1. Fine bins (all rows)

Validation:

| P bin | n | mean P | actual |
|---|---|---|---|
| 0.00-0.50 | 47,312 | 0.089 | 0.082 |
| 0.50-0.70 | 8,993 | 0.612 | 0.587 |
| 0.70-0.80 | 7,002 | 0.755 | 0.724 |
| 0.80-0.85 | 5,430 | 0.826 | 0.796 |
| 0.85-0.90 | 5,989 | 0.876 | 0.861 |
| 0.90-0.95 | 7,092 | 0.924 | 0.902 |
| 0.95-1.00 | 2,378 | 0.964 | 0.939 |

Test:

| P bin | n | mean P | actual |
|---|---|---|---|
| 0.00-0.50 | 11,485 | 0.125 | 0.118 |
| 0.50-0.70 | 3,233 | 0.608 | 0.597 |
| 0.70-0.80 | 2,346 | 0.752 | 0.754 |
| 0.80-0.85 | 1,446 | 0.826 | 0.805 |
| 0.85-0.90 | 2,075 | 0.877 | 0.861 |
| 0.90-0.95 | 2,461 | 0.924 | 0.931 |
| 0.95-1.00 | 689 | 0.960 | 0.955 |

Over all rows P is a little too *high* on validation in every bin (by 1 to 3 points) and close
to right on test (log loss 0.333 validation, 0.378 test). Nothing here says P is too low at the
top.

### 2. Regulars

Summary (bias and separation side by side):

| split | group | n | mean P | actual | bias | AUC within group |
|---|---|---|---|---|---|---|
| validation | regulars | 9,763 | 0.918 | 0.908 | +0.011 | 0.586 |
| validation | strict regulars | 5,485 | 0.929 | 0.919 | +0.011 | 0.576 |
| validation | regulars, not strict | 4,278 | 0.904 | 0.894 | +0.011 | 0.577 |
| test | regulars | 4,392 | 0.906 | 0.916 | -0.010 | 0.646 |
| test | strict regulars | 3,011 | 0.914 | 0.933 | -0.019 | 0.616 |
| test | regulars, not strict | 1,381 | 0.889 | 0.880 | +0.009 | 0.651 |

Fine bins, regulars (the first two bins have a handful of rows and mean nothing):

| P bin | val n | val mean P | val actual | test n | test mean P | test actual |
|---|---|---|---|---|---|---|
| 0.00-0.50 | 3 | 0.431 | 1.000 | 1 | 0.482 | 0.000 |
| 0.50-0.70 | 15 | 0.642 | 0.800 | 18 | 0.673 | 0.556 |
| 0.70-0.80 | 128 | 0.768 | 0.836 | 147 | 0.766 | 0.830 |
| 0.80-0.85 | 510 | 0.830 | 0.829 | 309 | 0.830 | 0.851 |
| 0.85-0.90 | 1,892 | 0.881 | 0.890 | 1,092 | 0.880 | 0.887 |
| 0.90-0.95 | 4,981 | 0.926 | 0.909 | 2,136 | 0.925 | 0.938 |
| 0.95-1.00 | 2,234 | 0.964 | 0.943 | 689 | 0.960 | 0.955 |

Strict regulars:

| P bin | val n | val mean P | val actual | test n | test mean P | test actual |
|---|---|---|---|---|---|---|
| 0.70-0.80 | 84 | 0.767 | 0.857 | 75 | 0.769 | 0.867 |
| 0.80-0.85 | 200 | 0.830 | 0.885 | 162 | 0.830 | 0.889 |
| 0.85-0.90 | 659 | 0.881 | 0.892 | 594 | 0.880 | 0.912 |
| 0.90-0.95 | 2,496 | 0.929 | 0.911 | 1,534 | 0.927 | 0.942 |
| 0.95-1.00 | 2,028 | 0.964 | 0.943 | 632 | 0.960 | 0.959 |

(Their 0.00-0.70 bins: 3 and 15 rows in validation, 1 and 13 in test.) For strict
regulars the bins at 0.70-0.85 under-predict in both seasons (e.g. strict regulars at 0.70-0.80: 0.77 predicted, 0.86-0.87
actual), but they hold a few hundred rows at most. The top bin is, if anything, over-confident
on validation (0.964 vs 0.943) and right on test.

Regulars on the test season with **no FPL flag** (`chance_next` null or 100), restricted to the
decision gameweeks with both a snapshot and known outcomes (4 and 12 in full, 13 for horizons 0-1,
14 for horizon 0 only; no snapshots were taken for 5-11):
977 rows, mean P 0.908, actual 0.924 (bias -1.6 points). The 34 regulars *with* a flag played
0.588 of the time against P 0.906, which is the flag's job and why raw P ignoring it is expected
to look high there. Fine bins for the no-flag regulars (small n, noisy):

| P bin | n | mean P | actual |
|---|---|---|---|
| 0.50-0.70 | 4 | 0.676 | 0.750 |
| 0.70-0.80 | 26 | 0.772 | 0.885 |
| 0.80-0.85 | 66 | 0.833 | 0.955 |
| 0.85-0.90 | 257 | 0.880 | 0.879 |
| 0.90-0.95 | 453 | 0.925 | 0.932 |
| 0.95-1.00 | 171 | 0.961 | 0.971 |

This is the one cut where P looks a bit low: the 0.80-0.85 bin (66 rows) played 95.5%. It is
about 1000 rows over 4 gameweeks, two of them partial, so it is a hint, not a result.

### 3. By horizon

| horizon | val n (all) | val P | val actual | val n (reg) | val P (reg) | val actual (reg) |
|---|---|---|---|---|---|---|
| 0 | 28,905 | 0.398 | 0.385 | 3,329 | 0.929 | 0.938 |
| 1 | 28,065 | 0.399 | 0.384 | 3,254 | 0.916 | 0.904 |
| 2 | 27,226 | 0.399 | 0.383 | 3,180 | 0.909 | 0.880 |

| horizon | test n (all) | test P | test actual | test n (reg) | test P (reg) | test actual (reg) |
|---|---|---|---|---|---|---|
| 0 | 8,588 | 0.469 | 0.464 | 1,555 | 0.926 | 0.946 |
| 1 | 7,911 | 0.468 | 0.461 | 1,467 | 0.901 | 0.918 |
| 2 | 7,236 | 0.467 | 0.461 | 1,370 | 0.889 | 0.882 |

Regulars: P falls with distance (0.93, 0.91, 0.89), and so do actual rates, because a player
who is fit today may not be in two weeks. Next## Schedule-adjusted ratings, 005

Question: do the v3 models get better if they are told how strong each club's attack and defence is
after allowing for the opponents it has faced, with last season's ratings as the starting point?
Built as an experiment with the keep-rule fixed in `tasks/005-schedule-adjusted-strength.md` before
any 2025-26 result. **Result: no. B (the only variant that could ship) fails lines 1 and 2 of the
rule. The test season (2026-27) was not loaded.** As the spec says, the
experiment columns (`FEATURES_RATINGS`, `FEATURES_MATCH_XG`, `FEATURES_MATCH_XG_PLAIN`), their tests
and the script were then **removed**; `transform/ratings.py`, the `team_ratings` table and their
tests stay. The script as it ran: `git show 1112bdd:scripts/experiment_ratings.py`; the columns are
in `git show 1112bdd:src/real_fpl/features/model_rows.py`.

### What was built

- `src/real_fpl/transform/ratings.py` (pure): expected xG of a side = `mu x att x def x (H or 1/H)`,
  fitted at every deadline t on that season's settled league matches with `gameweek < t`, a Poisson
  fit with a prior by fixed-point iteration, normalised so both ratings have geometric mean 1. The
  prior is last season's final rating pulled toward 1 by `RHO`, with weight `K` matches; promoted
  clubs get the mean of the relegated clubs' final ratings. `mu` and `H` also carry over (weight
  100 sides). 2023-24 starts cold (2022-23 is never used).
- `team_ratings (season, t, team, pl_team_id, att, def, mu, home, n_matches)`, written by
  `build-features` in the same transaction as `model_rows` (contract in `docs/contracts.md`).
- Experiment columns in `model_rows` (removed after the result, see above): A `FEATURES_RATINGS`
  (the four ratings), B `FEATURES_MATCH_XG` (`mu x att x def x H` for and against), C
  `FEATURES_MATCH_XG_PLAIN` (the same formula with plain season averages).
- `bootstrap_mse_diff`'s first argument is now `clusters` (players as before; matches for 005).
- `scripts/experiment_ratings.py` (`--grid` for k and rho; the validation run; `--test`), removed after the result; see 1112bdd.
- The code, constants and script were committed (1112bdd) before the script ran on 2025-26. Nothing
  was changed after the validation run, and no bug was found after it.

### Choosing k and rho (2024-25 team xG only)

Poisson deviance of the ratings' own xG predictions for every side of every 2024-25 league match
from gameweek 2 on (n = 740), ratings at that match's deadline, carried over from 2023-24:

```
Poisson deviance of the ratings' xG predictions, 2024-25, gameweek >= 2 (ratings carried over from 2023-24); n per cell as shown
rho     0.50     0.75     1.00
k                             
2    0.40185  0.40133  0.40163
4    0.39215  0.39123  0.39166
6    0.38719  0.38583  0.38624
10   0.38240  0.38010  0.38019
15   0.38045  0.37697  0.37633
25   0.38141  0.37587  0.37346
n = [740]; plain-averages reference (same rows): 0.43880

Lowest: k=25, rho=1.0, deviance 0.37346
Constants in transform/ratings.py: K=25, RHO=1.0
```

Chosen: **K = 25, RHO = 1.0** (deviance 0.3735 against 0.4388 for plain averages in C's formula on
the same rows). The best cell is on the grid's edge (largest k, largest rho); the grid was fixed in
the spec and was not extended. Disclosure: the placeholder constants in the working tree while the
grid ran were already 25 and 1.0 (an arbitrary first guess); the grid then picked the same pair, so
no constant changed after the run.

### Verdict on each line of the rule, for B (validation 2025-26, n=84,196, 840 players, 370 matches)

| Line | Result | Verdict |
|---|---|---|
| 1. `trees_v3` MSE below base, both 95% intervals wholly below 0 | B - base **+0.0043**, by player [-0.0113, +0.0200], by match [-0.0166, +0.0243] | **FAIL** |
| 2. `two_part_v3` MSE not higher than base (3 decimals) | base 3.8392, B 3.8490 | **FAIL** |
| 3. `trees_v3` bias per position at most 0.05, or at most base's + 0.02 | GKP -0.023, DEF -0.030, MID +0.049, FWD +0.039 (base -0.030, -0.040, +0.042, +0.042) | PASS |

B is not better than base, and A is worse (`trees_v3` +0.0245, player interval [+0.0026, +0.0450]).
C (for learning, cannot ship in this task) passes all three lines: `trees_v3` -0.0220, by player
[-0.0379, -0.0069], by match [-0.0398, -0.0040]; `two_part_v3` 3.8357 against 3.8392.

On this validation run C did better than B: B - C on `trees_v3` is +0.0263, by player
[+0.0108, +0.0426], by match [+0.0067, +0.0470]. The follow-up idea is "plain xG matchups" (C): the
same two columns from plain season-to-date averages, no ratings. But see "Two checks after the
result" below: the placebo check puts the size of this gap inside what refitting noise alone can
produce, so it is an idea to test properly, not an established gain, and the ratings are not shown
to be worse than plain averages. (C was not the rule's variant: it can't ship in this task, and
adopting it would need its own test-season check.)

Early against late gameweeks (`trees_v3`; decision_gw <= 12: n=24,189, 752 players, 130 matches;
> 12: n=60,007, 840 players, 260 matches). The hope was a gain early in the season, where plain
averages rest on 1-3 matches. Intervals: by player, then by match.

| Variant - base | decision_gw <= 12 | decision_gw > 12 |
|---|---|---|
| A | +0.0521 [+0.0016, +0.1022], [-0.0253, +0.1288] | +0.0133 [-0.0065, +0.0337], [-0.0202, +0.0426] |
| B | -0.0026 [-0.0312, +0.0272], [-0.0388, +0.0312] | +0.0072 [-0.0106, +0.0260], [-0.0183, +0.0308] |
| C | +0.0072 [-0.0224, +0.0367], [-0.0269, +0.0386] | -0.0338 [-0.0512, -0.0159], [-0.0557, -0.0133] |

Nothing early for B (-0.0026, intervals around 0), and C's gain is all in the later gameweeks.

### Checks

- `uv run pytest`: 318 passed with the columns in; 320 after removing them and adding the
  `team_ratings` leakage test. While the columns existed, `test_no_feature_sees_the_future` covered
  all eight and asserted that none was all NULL.
- That test failed when the ratings were fitted on `gameweek <= t` (for t = 2, 3, 4; at t = 5 the
  sample has no played match from gameweek 5 on to rewrite); undone. After the removal, a new
  test (`test_team_ratings_see_nothing_from_the_deadline_on`) reads `team_ratings` directly:
  rewrite everything from gameweek t on, rebuild, and att, def, mu, home and n_matches at deadlines
  <= t must not move, with rows present and no NULLs. It fails for t = 2, 3, 4 with
  `gameweek <= t` in the fit; undone.
- All 52 existing `model_rows` columns have the same per-column md5 before and after (rows up to
  2026-27 decision_gw 16; the live deadline 17 appeared in between and was left out of the
  comparison). `real-fpl train --no-write` prints the same report before and after (`diff` empty).
- `bootstrap_mse_diff` by player gives the numbers it gave before the rename (pinned in
  `tests/test_model.py`, captured from the old version).
- The script's base equals `train`'s validation lines for `trees_v3` and `two_part_v3` (12 lines: n,
  RMSE, Poisson deviance, bias). The script's own ratings equal `team_ratings` in the database
  (2,220 rows, max difference 1e-15). The script asserts that the training seasons are exactly
  2024-25 (never 2022-23 or 2023-24, none from the scored season or later) and that no 2026-27 row
  it scores has `decision_gw` or `gameweek` above 15 (that branch never ran, see below).
- `build-features`: 6.7 s wall (was about 7 s).
- Smoke runs, not part of the result: the whole script ran on shifted seasons (train 2023-24,
  "validate" 2024-25) to find bugs, and `test_check` on 2022-23 / 2023-24 / 2024-25 with a faked
  snapshot list. The shifted-validation numbers (the ratings were tuned on 2024-25) were not used
  for anything. `test_check` has therefore only been run on shifted data, never on 2026-27.

### Sanity

After 2025-26 the top attacks are Man City, Chelsea, Liverpool, Arsenal, Bournemouth; the bottom are
Burnley, Sunderland, Wolves. The best defence is Arsenal (0.59), then Man City and Liverpool; the
leakiest is Burnley (1.41). mu is 1.44 at GW2's deadline and 1.41 at the end of 2025-26, H 1.07 and
1.10 (full table below).

### Two checks after the result

Run by the planner after the verdict, post hoc, read-only, and **not part of the rule**.

**a. How well each formula forecasts a club's actual xG in its next match** (horizon 0, 2025-26,
per club-match; ratings = `match_xg_for`, plain = `match_xg_for_plain`):

| decision_gw | n | ratings: Poisson deviance, correlation | plain: Poisson deviance, correlation |
|---|---|---|---|
| <= 12 | 220 | 0.4128, 0.433 | 0.5831, 0.253 |
| > 12 | 520 | 0.3562, 0.375 | 0.3703, 0.372 |

So the ratings forecast a club's xG much better early in the season and about equally later, but
that did not improve player points.

**b. Placebo.** Two columns of random numbers (gamma, shape 8, mean 1.4, one draw per club-match)
were added to v3 and tuned on validation the same way, except that P's size was chosen from
100/200/400 iterations instead of 200/500 (base MSE 3.8478 in that run). Six seeds, `trees_v3` MSE
minus base: -0.0141, +0.0162, -0.0085, +0.0185, -0.0027, +0.0192. So refitting with extra useless
columns alone moves MSE by about that much. The bootstrap doesn't cover this, because it keeps the
fitted models fixed and only resamples rows. C's -0.0220 is only just outside that range, and its
`two_part_v3` gain is -0.0034, so C is an idea to test properly, not an established gain; B's
+0.0043 and A's +0.0245 are likewise not clearly different from noise (A only slightly above it).

### Tables from the script output that support the verdict

The rest (the A and C score tables, A - base, C - base) can be reproduced from `1112bdd`.

```
base == train's validation report on 12 lines (n, RMSE, Poisson deviance, bias).
constants: K=25, RHO=1.0, K_LEAGUE=100
Validation (2025-26): n=84196, players=840, matches=370; trained on 2024-25 (n train=77142)

=== base: extra columns ('minutes_last',) ===
                     group       model     n   rmse    mse  poisson_dev    bias
                       all    trees_v3 84196 1.9616 3.8479       1.5612  0.0068
                       all two_part_v3 84196 1.9594 3.8392       1.5556  0.0164
regulars (60+ min, last 4)    trees_v3 19295 3.1161 9.7099       2.8597  0.0335
regulars (60+ min, last 4) two_part_v3 19295 3.1143 9.6988       2.8549  0.0278
                       GKP    trees_v3  9699 1.4140 1.9993       0.9524 -0.0304
                       GKP two_part_v3  9699 1.4184 2.0119       0.9502 -0.0089
                       DEF    trees_v3 27579 2.1375 4.5690       1.9110 -0.0396
                       DEF two_part_v3 27579 2.1332 4.5504       1.9023 -0.0281
                       MID    trees_v3 37650 1.9127 3.6586       1.4605  0.0416
                       MID two_part_v3 37650 1.9127 3.6585       1.4565  0.0544
                       FWD    trees_v3  9268 2.0990 4.4058       1.5662  0.0424
                       FWD two_part_v3  9268 2.0902 4.3688       1.5597  0.0206
                       h=0    trees_v3 28905 1.9201 3.6868       1.4371 -0.0081
                       h=0 two_part_v3 28905 1.9198 3.6857       1.4377  0.0173
                       h=1    trees_v3 28065 1.9706 3.8834       1.5867  0.0087
                       h=1 two_part_v3 28065 1.9679 3.8724       1.5798  0.0152
                       h=2    trees_v3 27226 1.9956 3.9823       1.6666  0.0206
                       h=2 two_part_v3 27226 1.9919 3.9678       1.6557  0.0166
         decision_gw <= 12    trees_v3 24189 2.0301 4.1215       1.6144 -0.0064
         decision_gw <= 12 two_part_v3 24189 2.0364 4.1469       1.6240  0.0138
          decision_gw > 12    trees_v3 60007 1.9333 3.7376       1.5397  0.0121
          decision_gw > 12 two_part_v3 60007 1.9275 3.7151       1.5280  0.0174
chosen trees_v3: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
chosen two_part_v3: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
P(plays): 200 iterations
          rows     n  log_loss    auc
      all rows 84196    0.3188 0.9321
minutes_l4 > 0 41683    0.4827 0.7797

=== B: extra columns ('minutes_last', 'match_xg_for', 'match_xg_against') ===
                     group       model     n   rmse    mse  poisson_dev    bias
                       all    trees_v3 84196 1.9627 3.8522       1.5624  0.0139
                       all two_part_v3 84196 1.9619 3.8490       1.5593  0.0144
regulars (60+ min, last 4)    trees_v3 19295 3.1166 9.7129       2.8570  0.0399
regulars (60+ min, last 4) two_part_v3 19295 3.1167 9.7139       2.8598  0.0045
                       GKP    trees_v3  9699 1.4199 2.0162       0.9595 -0.0227
                       GKP two_part_v3  9699 1.4226 2.0237       0.9504 -0.0192
                       DEF    trees_v3 27579 2.1345 4.5560       1.9040 -0.0298
                       DEF two_part_v3 27579 2.1370 4.5666       1.9099 -0.0242
                       MID    trees_v3 37650 1.9167 3.6736       1.4644  0.0494
                       MID two_part_v3 37650 1.9164 3.6727       1.4603  0.0535
                       FWD    trees_v3  9268 2.0989 4.4052       1.5753  0.0385
                       FWD two_part_v3  9268 2.0833 4.3401       1.5561  0.0054
                       h=0    trees_v3 28905 1.9198 3.6856       1.4377  0.0024
                       h=0 two_part_v3 28905 1.9198 3.6857       1.4376  0.0168
                       h=1    trees_v3 28065 1.9705 3.8828       1.5866  0.0153
                       h=1 two_part_v3 28065 1.9711 3.8853       1.5865  0.0123
                       h=2    trees_v3 27226 1.9994 3.9976       1.6700  0.0248
                       h=2 two_part_v3 27226 1.9962 3.9849       1.6606  0.0139
         decision_gw <= 12    trees_v3 24189 2.0295 4.1188       1.6157 -0.0005
         decision_gw <= 12 two_part_v3 24189 2.0309 4.1245       1.6163  0.0101
          decision_gw > 12    trees_v3 60007 1.9351 3.7448       1.5409  0.0198
          decision_gw > 12 two_part_v3 60007 1.9334 3.7380       1.5364  0.0161
chosen trees_v3: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
chosen two_part_v3: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
P(plays): 200 iterations
          rows     n  log_loss    auc
      all rows 84196    0.3192 0.9320
minutes_l4 > 0 41683    0.4839 0.7785

B - base, MSE difference with 95% intervals by player and by match (1000 draws, seed 0):
                     group       model     n  players  matches  mse_diff  player_lo  player_hi  match_lo  match_hi
                       all    trees_v3 84196      840      370    0.0043    -0.0113     0.0200   -0.0166    0.0243
                       all two_part_v3 84196      840      370    0.0098    -0.0067     0.0283   -0.0095    0.0284
regulars (60+ min, last 4)    trees_v3 19295      400      370    0.0030    -0.0602     0.0577   -0.0755    0.0834
regulars (60+ min, last 4) two_part_v3 19295      400      370    0.0151    -0.0457     0.0790   -0.0603    0.0862
                       GKP    trees_v3  9699       97      370    0.0169    -0.0220     0.0513   -0.0184    0.0516
                       GKP two_part_v3  9699       97      370    0.0118    -0.0155     0.0432   -0.0177    0.0411
                       DEF    trees_v3 27579      270      370   -0.0130    -0.0402     0.0133   -0.0455    0.0194
                       DEF two_part_v3 27579      270      370    0.0162    -0.0051     0.0397   -0.0190    0.0496
                       MID    trees_v3 37650      379      370    0.0150    -0.0062     0.0375   -0.0077    0.0381
                       MID two_part_v3 37650      379      370    0.0142    -0.0136     0.0439   -0.0118    0.0403
                       FWD    trees_v3  9268       94      370   -0.0007    -0.0553     0.0491   -0.0669    0.0666
                       FWD two_part_v3  9268       94      370   -0.0288    -0.0855     0.0229   -0.0848    0.0300
                       h=0    trees_v3 28905      840      370   -0.0012    -0.0197     0.0177   -0.0261    0.0216
                       h=0 two_part_v3 28905      840      370   -0.0000    -0.0186     0.0210   -0.0240    0.0234
                       h=1    trees_v3 28065      838      360   -0.0006    -0.0193     0.0169   -0.0252    0.0237
                       h=1 two_part_v3 28065      838      360    0.0129    -0.0061     0.0328   -0.0100    0.0349
                       h=2    trees_v3 27226      832      350    0.0153    -0.0035     0.0353   -0.0107    0.0393
                       h=2 two_part_v3 27226      832      350    0.0172    -0.0024     0.0381   -0.0056    0.0381
         decision_gw <= 12    trees_v3 24189      752      130   -0.0026    -0.0312     0.0272   -0.0388    0.0312
         decision_gw <= 12 two_part_v3 24189      752      130   -0.0224    -0.0532     0.0089   -0.0616    0.0118
          decision_gw > 12    trees_v3 60007      840      260    0.0072    -0.0106     0.0260   -0.0183    0.0308
          decision_gw > 12 two_part_v3 60007      840      260    0.0228     0.0027     0.0454    0.0009    0.0459

B - C (does the schedule adjustment + carry-over add anything over plain averages?):
                     group       model     n  players  matches  mse_diff  player_lo  player_hi  match_lo  match_hi
                       all    trees_v3 84196      840      370    0.0263     0.0108     0.0426    0.0067    0.0470
                       all two_part_v3 84196      840      370    0.0133    -0.0044     0.0322   -0.0095    0.0357
regulars (60+ min, last 4)    trees_v3 19295      400      370    0.0746     0.0172     0.1354   -0.0063    0.1528
regulars (60+ min, last 4) two_part_v3 19295      400      370    0.0462    -0.0184     0.1151   -0.0430    0.1285
                       GKP    trees_v3  9699       97      370    0.0135    -0.0237     0.0489   -0.0243    0.0487
                       GKP two_part_v3  9699       97      370    0.0215    -0.0092     0.0577   -0.0117    0.0530
                       DEF    trees_v3 27579      270      370    0.0300     0.0053     0.0576   -0.0027    0.0621
                       DEF two_part_v3 27579      270      370    0.0302     0.0069     0.0544   -0.0116    0.0706
                       MID    trees_v3 37650      379      370    0.0258    -0.0000     0.0504    0.0021    0.0515
                       MID two_part_v3 37650      379      370    0.0208    -0.0093     0.0495   -0.0067    0.0478
                       FWD    trees_v3  9268       94      370    0.0310    -0.0226     0.0856   -0.0370    0.0946
                       FWD two_part_v3  9268       94      370   -0.0759    -0.1473    -0.0073   -0.1383   -0.0197
                       h=0    trees_v3 28905      840      370    0.0192     0.0007     0.0387   -0.0047    0.0449
                       h=0 two_part_v3 28905      840      370    0.0090    -0.0118     0.0307   -0.0199    0.0377
                       h=1    trees_v3 28065      838      360    0.0238     0.0059     0.0414   -0.0011    0.0480
                       h=1 two_part_v3 28065      838      360    0.0173    -0.0014     0.0378   -0.0087    0.0443
                       h=2    trees_v3 27226      832      350    0.0365     0.0173     0.0571    0.0101    0.0592
                       h=2 two_part_v3 27226      832      350    0.0137    -0.0066     0.0360   -0.0111    0.0383
         decision_gw <= 12    trees_v3 24189      752      130   -0.0099    -0.0425     0.0222   -0.0467    0.0273
         decision_gw <= 12 two_part_v3 24189      752      130   -0.0150    -0.0496     0.0190   -0.0554    0.0248
          decision_gw > 12    trees_v3 60007      840      260    0.0409     0.0223     0.0606    0.0161    0.0655
          decision_gw > 12 two_part_v3 60007      840      260    0.0247     0.0051     0.0477   -0.0000    0.0501

=== ratings after the whole of 2025-26 (t = 39), K=25, RHO=1.0 ===
top 5 by att:
       name   att  n_matches
   Man City 1.334         38
    Chelsea 1.267         38
  Liverpool 1.255         38
    Arsenal 1.217         38
Bournemouth 1.165         38
bottom 5 by att:
         name   att  n_matches
Nott'm Forest 0.882         38
      Everton 0.871         38
       Wolves 0.742         38
   Sunderland 0.724         38
      Burnley 0.656         38
top 5 by def:
      name   def  n_matches
   Burnley 1.405         38
     Leeds 1.143         38
  West Ham 1.134         38
Sunderland 1.126         38
    Wolves 1.097         38
bottom 5 by def:
     name   def  n_matches
  Man Utd 0.971         38
 Brighton 0.964         38
Liverpool 0.875         38
 Man City 0.858         38
  Arsenal 0.593         38

mu (mean xG per side) and H per season: at GW2's deadline and after the whole season
          mu_t2    H_t2  mu_end   H_end  last_t
season                                         
2023-24  1.7080  1.0585  1.5769  1.1398      39
2024-25  1.5292  1.1144  1.4633  1.0665      39
2025-26  1.4398  1.0720  1.4124  1.1039      39
script's ratings == team_ratings in the database (2220 rows, max difference 1.1e-15).

THE RULE (fixed in tasks/005 before any result on 2025-26)

-- A (for learning; cannot ship in this task)
1. trees_v3 MSE: base 3.8479, variant 3.8724; variant - base +0.0245, 95% by player [+0.0026, +0.0450], by match [-0.0073, +0.0593] (both wholly below 0): FAIL
2. two_part_v3 MSE: base 3.8392, variant 3.8670 (compared to 3 decimals): FAIL
3. trees_v3 bias per position, size <= 0.05 or <= base's + 0.02:
     GKP: base -0.0304, variant -0.0381  ok
     DEF: base -0.0396, variant -0.0381  ok
     MID: base +0.0416, variant +0.0530  ok
     FWD: base +0.0424, variant +0.0548  ok
   PASS
   -> FAILS validation.

-- B
1. trees_v3 MSE: base 3.8479, variant 3.8522; variant - base +0.0043, 95% by player [-0.0113, +0.0200], by match [-0.0166, +0.0243] (both wholly below 0): FAIL
2. two_part_v3 MSE: base 3.8392, variant 3.8490 (compared to 3 decimals): FAIL
3. trees_v3 bias per position, size <= 0.05 or <= base's + 0.02:
     GKP: base -0.0304, variant -0.0227  ok
     DEF: base -0.0396, variant -0.0298  ok
     MID: base +0.0416, variant +0.0494  ok
     FWD: base +0.0424, variant +0.0385  ok
   PASS
   -> FAILS validation.

-- C (for learning; cannot ship in this task)
1. trees_v3 MSE: base 3.8479, variant 3.8259; variant - base -0.0220, 95% by player [-0.0379, -0.0069], by match [-0.0398, -0.0040] (both wholly below 0): PASS
2. two_part_v3 MSE: base 3.8392, variant 3.8357 (compared to 3 decimals): PASS
3. trees_v3 bias per position, size <= 0.05 or <= base's + 0.02:
     GKP: base -0.0304, variant -0.0415  ok
     DEF: base -0.0396, variant -0.0491  ok
     MID: base +0.0416, variant +0.0425  ok
     FWD: base +0.0424, variant +0.0371  ok
   PASS
   -> PASSES validation.

NOTE: C equals or beats B on trees_v3: write down 'plain xG matchups' as a follow-up idea.

B passes validation: False
B fails: the test season was not loaded or scored.
```
