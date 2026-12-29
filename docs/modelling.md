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
who is fit today may not be in two weeks. Next-match P is slightly low for regulars on test
(0.926 vs 0.946, 2 points) and slightly high two weeks out on validation (0.909 vs 0.880).

### 4. Where the doubt comes from

Permutation importance on validation (how much log loss rises when one feature is shuffled):

| feature | log loss increase |
|---|---|
| minutes_l4 | 0.139 |
| price | 0.011 |
| xg90 | 0.009 |
| minutes_pm | 0.009 |
| bps_pm | 0.006 |
| points_l4 | 0.005 |
| n_listed | 0.004 |
| n_apps | 0.003 |
| everything else | 0.002 or less |

P is almost entirely `minutes_l4`; `start_rate` scores 0.001. Live rows, decision GW 15,
horizon 0 (the classifier fitted on all known rows; the raw P, no flag applied):

| | median regular | Vuskovic | Calafiori | Haaland |
|---|---|---|---|---|
| minutes_l4 | 90.0 | 78.25 | 48.75 | 90.0 |
| minutes_pm | 86.5 | 85.7 | 68.7 | 89.2 |
| start_rate | 1.000 | 1.000 | 0.857 | 1.000 |
| n_apps / n_listed | 14 / 14 | 14 / 14 | 13 / 14 | 14 / 14 |
| price | 5.1 | 5.4 | 5.7 | 15.7 |
| xg90 | 0.056 | 0.119 | 0.118 | 0.708 |
| P | 0.934 | 0.877 | 0.728 | 0.969 |

(The full feature list is in the script's output.) The low P of these players is explained by
`minutes_l4`: Vuskovic averaged 78 minutes over his last 4 because of one match (43 minutes in
GW12, 90 in the others), Calafiori 49 (90, 45, 0, 60: he missed GW13 altogether). "Featured in 15/15" counts 10 minutes
as a match; the model sees minutes, which is a different thing. Even Haaland, at 90 minutes
and a 100% start rate, gets 0.969, close to the ceiling the model ever uses.

### 5. What the label counts

The data cannot tell "on the bench, unused" from "not in the squad": both are a `player_gw`
row with 0 minutes. So rows are grouped by the past instead (share of rows with 0 minutes):

| group | train n | train zero share | validation n | validation zero share |
|---|---|---|---|---|
| never played this season (`n_apps = 0`) | 24,765 | 0.968 | 33,526 | 0.979 |
| played, but not in the last 4 | 10,108 | 0.869 | 8,987 | 0.845 |
| in between | 32,562 | 0.337 | 31,920 | 0.330 |
| regulars | 9,707 | 0.090 | 9,763 | 0.092 |

Of all 0-minute training rows, 54% belong to players who had never played yet and only 2% to
regulars. Test of the "fringe rows drag regulars down" idea: refit the same classifier on rows
with `minutes_l4 > 0` only (42,269 of 77,142 rows) and score on validation:

| group | fit | n | mean P | actual | log loss | AUC |
|---|---|---|---|---|---|---|
| regulars | all rows (as shipped) | 9,763 | 0.918 | 0.908 | 0.3079 | 0.586 |
| regulars | `minutes_l4 > 0` rows | 9,763 | 0.919 | 0.908 | 0.3104 | 0.580 |
| strict regulars | all rows | 5,485 | 0.929 | 0.919 | 0.2866 | 0.576 |
| strict regulars | `minutes_l4 > 0` rows | 5,485 | 0.929 | 0.919 | 0.2877 | 0.579 |
| `minutes_l4 > 0` | all rows | 41,683 | 0.745 | 0.726 | 0.5115 | 0.745 |
| `minutes_l4 > 0` | `minutes_l4 > 0` rows | 41,683 | 0.748 | 0.726 | 0.5150 | 0.741 |

The restricted fit changes regulars' P by 0.001 and is slightly worse on log loss. So the
fringe rows are **not** dragging regulars' P down. Limit: this splits by past minutes, not by
squad status, so it says nothing about whether benched and unlisted players should be told apart.

### 6. What it costs (test season)

Poisson deviance and squared error of `two_part_v1`, then with P replaced by the actual share
of its fine bin (rows with P >= 0.5 only; lower bins are too coarse). **The bin rates use the
test outcomes, so this is an optimistic bound on recalibrating P**, and says nothing about what
better features could buy.

| group | prediction | n | Poisson deviance | mean squared error | bias |
|---|---|---|---|---|---|
| all | as fitted | 23,735 | 1.875 | 4.562 | -0.024 |
| all | P bin-rate | 23,735 | 1.876 | 4.562 | -0.035 |
| regulars | as fitted | 4,392 | 2.947 | 10.882 | -0.247 |
| regulars | P bin-rate | 4,392 | 2.952 | 10.892 | -0.264 |
| strict regulars | as fitted | 3,011 | 2.969 | 11.406 | -0.321 |
| strict regulars | P bin-rate | 3,011 | 2.973 | 11.415 | -0.338 |

Recalibrating P by bin buys **nothing** (it is no better, even with the answers in hand). The
regulars' error is dominated by how many points they score when they play (S), not by P.
(Their bias of -0.25 points is an S matter, not a P one.)

### Limits

One and a half seasons of testing; n counts correlated rows; the flag cut covers 4 decision
gameweeks, two of them partial; raw P is measured, not the flag-adjusted one in `two_part_v1_avail` (the UI's "if he plays" and the transfer
advice read that version; the UI's main prediction is `trees_v1_avail`, which has no P); the evidence
players were read off the live model, whose P differs from the spec's table by a few points
(Calafiori 0.73 here against 0.66 then) because the data had moved on.

### Candidate fixes (not implemented; 003b to decide)

1. **Start-based features** (starts in the last N, consecutive starts, minutes of the last 2 and
   6). This attacks *separation*: P leans on one feature (`minutes_l4`) and the AUC among
   regulars is only 0.59-0.65. It would move P for players like Vuskovic and Calafiori whose
   `minutes_l4` is dragged down by one short match. It needs a new `model_rows` column per
   feature and must keep `test_no_feature_sees_the_future` passing. Changes `FEATURES`, so S and
   the trees see it too.
2. **A calibration step fitted on the validation season** (isotonic or Platt, on a classifier
   fitted on the earlier season). This attacks *bias*, which is small and changes sign between
   seasons, and item 6 shows no gain, so it is the least promising. It would change no feature,
   only a mapping applied to P (e.g. 0.70-0.85 up a few points).
3. **Fix the flag handling instead of P** (mostly 012c's and `availability.py`'s ground): the one
   real error found is flagged regulars (34 rows, 0.906 predicted vs 0.588 actual), which is
   what `two_part_v1_avail` already addresses, and a per-player flag-free P could be checked
   against more snapshot gameweeks as they accumulate. Changes nothing in the P model.

My reading: the evidence players look low because their last-4 minutes were pulled down, not
because regulars as a group are under-predicted; option 1 is the one that could help, and its
benefit is in ranking, not in a level shift.

## Defensive-contribution (DC) points are predicted separately in v2 (task 004)

DC points (2 per match at a position's threshold, `DC_THRESHOLD`) began in 2025-26. A model
trained on 2024-25 learns a points level that no longer exists, so on validation defenders came
out 0.17-0.20 too low. `trees_v2` and `two_part_v2` therefore split the target:

- `points = points_ex_dc + dc_points`, both target-side columns of `model_rows`.
- The trees predict `points_ex_dc` from `FEATURES_EX_DC`, where points per match and the last-4
  average also leave DC points out. Otherwise the higher 2025-26 level would read as better form.
- Expected DC points are a formula, because the first training season has no DC data:
  `2 x P(plays) x rate`, with `rate = (hits + k x position share) / (appearances + k)`. The
  position share counts only gameweeks before the deadline.

Why not a "rules era" column or season weights: validation trains on 2024-25 alone, where an era
column is constant and weights change nothing, so neither could be judged there.

Result: the validation bias for defenders nearly disappears and RMSE improves slightly. On
2026-27 to GW15 v2 is no better than v1, because v1 is by then also trained on 2025-26 and has
seen DC points. v1 stays the version the UI shows.

**Older seasons (task 015).** 2022-23 and 2023-24 are in `model_rows`, but `train.load` reads only
the seasons in `SPLIT` unless asked, so no model trains on them. 016
(below) tested 2023-24 and didn't adopt it.

**Never train on 2022-23 as it is stored.** For GW1-15 the source has 0 where starts, xG and xGC are
really unknown (they only appear from GW16), so `start_rate`, `xg90` and the team xG features are
wrong all season. Its minutes, points and cup matches are fine.

## Older training seasons, 016

Question: does training on 2023-24 as well (plus1) beat training on 2024-25 alone (base), both
scored on 2025-26? The rule was fixed in `tasks/016` before any result. Reproduce with
`scripts/experiment_seasons.py` (read-only; not kept on `master`, see commit 3d7e97d). Each variant picks its own sizes, loss
and `k` on validation, as `train` does; the base rows equal `real-fpl train`'s validation rows.
Only the v2 models are judged; `trees_v1` is shown for comparison. Validation n = 84,196 rows,
840 players. `mse` is rmse squared; `bias` is mean prediction minus mean actual.

### Base: trained on 2024-25 (77,142 training rows)

```
                     group       model     n   rmse    mse  poisson_dev    bias
                       all    trees_v2 84196 1.9786 3.9147       1.6041  0.0020
                       all two_part_v2 84196 1.9766 3.9070       1.5955  0.0304
                       all    trees_v1 84196 1.9881 3.9525       1.6252 -0.0775
regulars (60+ min, last 4)    trees_v2 19295 3.1243 9.7610       2.8866 -0.0050
regulars (60+ min, last 4) two_part_v2 19295 3.1225 9.7502       2.8794  0.0348
regulars (60+ min, last 4)    trees_v1 19295 3.1448 9.8899       2.9405 -0.2216
     next match only (h=0)    trees_v2 28905 1.9457 3.7857       1.4982 -0.0094
     next match only (h=0) two_part_v2 28905 1.9448 3.7822       1.4947  0.0290
     next match only (h=0)    trees_v1 28905 1.9576 3.8323       1.5188 -0.0893
                       GKP    trees_v2  9699 1.4362 2.0626       1.0055 -0.0452
                       GKP two_part_v2  9699 1.4331 2.0539       0.9814  0.0007
                       GKP    trees_v1  9699 1.4362 2.0626       1.0055 -0.0452
                       DEF    trees_v2 27579 2.1548 4.6432       1.9555 -0.0492
                       DEF two_part_v2 27579 2.1525 4.6333       1.9506 -0.0139
                       DEF    trees_v1 27579 2.1733 4.7232       2.0054 -0.1970
                       MID    trees_v2 37650 1.9311 3.7292       1.5009  0.0444
                       MID two_part_v2 37650 1.9282 3.7180       1.4912  0.0669
                       MID    trees_v1 37650 1.9377 3.7548       1.5115 -0.0246
                       FWD    trees_v2  9268 2.1068 4.4385       1.6041  0.0319
                       FWD two_part_v2  9268 2.1101 4.4526       1.6048  0.0449
                       FWD    trees_v1  9268 2.1072 4.4402       1.6043  0.0292
```

### plus1: trained on 2023-24 + 2024-25 (161,260 training rows)

```
                     group       model     n   rmse    mse  poisson_dev    bias
                       all    trees_v2 84196 1.9681 3.8733       1.5833  0.0315
                       all two_part_v2 84196 1.9688 3.8761       1.5846  0.0376
                       all    trees_v1 84196 1.9737 3.8954       1.5954 -0.0458
regulars (60+ min, last 4)    trees_v2 19295 3.1005 9.6134       2.8399  0.0807
regulars (60+ min, last 4) two_part_v2 19295 3.1019 9.6215       2.8405  0.0664
regulars (60+ min, last 4)    trees_v1 19295 3.1111 9.6792       2.8676 -0.1331
     next match only (h=0)    trees_v2 28905 1.9375 3.7538       1.4825  0.0197
     next match only (h=0) two_part_v2 28905 1.9360 3.7479       1.4817  0.0367
     next match only (h=0)    trees_v1 28905 1.9441 3.7794       1.4937 -0.0581
                       GKP    trees_v2  9699 1.4193 2.0143       0.9743  0.0022
                       GKP two_part_v2  9699 1.4105 1.9896       0.9655  0.0116
                       GKP    trees_v1  9699 1.4193 2.0143       0.9743  0.0022
                       DEF    trees_v2 27579 2.1403 4.5810       1.9287 -0.0209
                       DEF two_part_v2 27579 2.1398 4.5787       1.9309 -0.0085
                       DEF    trees_v1 27579 2.1527 4.6342       1.9611 -0.1640
                       MID    trees_v2 37650 1.9233 3.6990       1.4842  0.0783
                       MID two_part_v2 37650 1.9284 3.7187       1.4898  0.0823
                       MID    trees_v1 37650 1.9257 3.7083       1.4873  0.0107
                       FWD    trees_v2  9268 2.1026 4.4211       1.5955  0.0284
                       FWD two_part_v2  9268 2.0974 4.3990       1.5869  0.0203
                       FWD    trees_v1  9268 2.1036 4.4251       1.5964  0.0258
```

Log loss of P on validation: base 0.3329, plus1 0.3298. Both variants chose the same settings:
Poisson trees, 200 iterations, `k` = 5, P with 200 iterations.

### The rule, line by line (script output)

``` (fixed in tasks/016 before any result)
1. trees_v2 MSE: base 3.9147, plus1 3.8733; plus1 - base -0.0414, 95% interval [-0.0604, -0.0238] (1000 draws, resampling players, seed 0): PASS
2. two_part_v2 MSE: base 3.9070, plus1 3.8761 (compared to 3 decimals): PASS
3. trees_v2 bias per position (base, plus1), limit +-0.05:
     GKP: base -0.0452, plus1 +0.0022  ok
     DEF: base -0.0492, plus1 -0.0209  ok
     MID: base +0.0444, plus1 +0.0783  OUTSIDE
     FWD: base +0.0319, plus1 +0.0284  ok
   FAIL

plus1 FAILS validation.
The test season was not loaded or scored.
```

- **Line 1 passes.** `trees_v2` MSE falls by 0.0414 (about 1.1%), 95% interval (players
  resampled, 1,000 draws, seed 0) [-0.0604, -0.0238], wholly below 0.
- **Line 2 passes.** `two_part_v2` MSE 3.9070 -> 3.8761.
- **Line 3 fails.** MID `trees_v2` bias goes from +0.044 (inside the limit) to +0.078 (outside
  +-0.05). Base's is not outside, so the exception does not apply.

**Verdict: plus1 fails the rule, so nothing ships.** The rule was not changed because the result
is close on one line, and the gain on lines 1 and 2 is real by the interval. The veto on 2026-27
was not run, the script did not load or score the test season, and no step 2 was started.

What the table suggests, for whoever picks this up (not a tested claim): the extra season lowers
error everywhere (every position's MSE falls) but pushes MID predictions up by 0.03; a
position-level level shift might be a cheap fix, but trying it would be a new experiment with its
own rule. The data stays in `model_rows`; 003b and 004a use it.


## The last match, 003b

Question: does giving the v2 models his minutes in the last match (`minutes_last`), and how many
starts in a row he has (`start_streak`), make them better? `minutes_last` does and is now in v3,
which is stored in the background (see "Step 2" at the end of this section). `start_streak` didn't
add enough and was removed.

Everything up to "Step 2" describes the experiment as it was run, with both columns and on the v2
models. Its script was deleted afterwards: `git show 5343cf0:scripts/experiment_last_match.py`.

### Result, in short

- **Test season, check b, first: the difference is above 0.** On `trees_v2_avail`, horizon 0,
  deadlines 4, 12, 13, 14, 15 (n=3,359, 679 players), `last` minus base is **+0.0025**, 95% interval
  [-0.0553, +0.0611]. The same rows without the flag: -0.0537 [-0.1187, +0.0113]. The estimate
  goes from a gain to nothing once the flag is applied, which is what we'd see if the flag already
  covered it, but both intervals include 0 and are too wide to tell. Five deadlines can't show
  whether the gain survives the flag. The variant is not dropped (interval not wholly above 0).
- **Validation (2025-26): `last` passes all three lines.** `last+streak` passes too, but does not
  add enough on top of `last` for the choice rule. Chosen: **`last`**.
- **Test, check a:** all rows, deciding GW <= 15 (n=25,766, 679 players): `last` minus base
  **-0.0561** [-0.0828, -0.0275] (MSE 4.6256 -> 4.5695). Not dropped.
- **Line 3 is looser than 016's** (size of the `trees_v2` bias at most 0.05, or at most 0.02
  above base's), set after 016's result but before any 003b result on 2025-26. 016's variant
  would fail it too: MID +0.078 against base's 0.044 + 0.02 = 0.064.
- **A disclosure:** while checking the script's test-season code on older seasons, a smoke run
  trained on 2023-24 and scored `last+streak` against base on 2024-25 -> 2025-26 (all rows,
  `trees_v2`: -0.071 [-0.100, -0.044]; that is training on 2023-24, which 003b does not use). It
  was run before the validation run and no setting or rule depended on it, but it was a glimpse
  of 2025-26 for these columns.

### Checks

- Every existing `model_rows` column is identical before and after (all 349,107 rows, 51 columns,
  compared as data frames); `train --no-write` prints the same report.
- The leakage test now also rewrites the future as `minutes = 45, starts = 1 - starts` and covers
  `FEATURES_LAST`. Reading either new column one match too late (a `LEAD` over the player's
  matches in `player_running`) makes it fail for t = 2, 3 and 4, for `minutes_last` and for
  `start_streak` each on its own.
- The script's base row equals `train`'s validation scores for `trees_v2` and `two_part_v2`
  (n, RMSE, Poisson deviance, bias on 12 lines). It asserts no training row is from 2025-26 or
  later or from 2022-23, that the v2 fits use `FEATURES_EX_DC` plus the variant's columns, and
  that no 2026-27 row it scores has `decision_gw` or `gameweek` above 15.

### Verdict on each line of the rule (validation 2025-26, n=84,196)

| Line | last | last+streak |
|---|---|---|
| 1. `trees_v2` MSE below base, whole interval below 0 | 3.8479 vs 3.9147: -0.0668 [-0.0861, -0.0493] PASS | 3.8396: -0.0751 [-0.0934, -0.0574] PASS |
| 2. `two_part_v2` MSE not higher (3 decimals) | 3.8392 vs 3.9070 PASS | 3.8336 PASS |
| 3. bias size <= 0.05 or <= base's + 0.02 | GKP -0.030, DEF -0.040, MID +0.042, FWD +0.042 PASS | -0.033, -0.046, +0.038, +0.034 PASS |

Base's biases: GKP -0.045, DEF -0.049, MID +0.044, FWD +0.032. `last+streak` against `last`:
`trees_v2` -0.0083 [-0.0191, +0.0013], `two_part_v2` -0.0056 [-0.0171, +0.0065]: neither has the
whole interval below 0, so the streak does not add, and `last` is chosen.

Reported, not judged: the bias change from base for `last` is GKP +0.015 [+0.003, +0.027], DEF
+0.010 [-0.000, +0.019], MID -0.003 [-0.010, +0.004], FWD +0.011 [-0.011, +0.033]. MID's jump
after decision_gw 19 stays (base +0.013 -> +0.073, `last` +0.009 -> +0.071). The "points if he
plays" table shows S v1 is lower than the v2 versions (bias -0.217 against -0.010 for base and -0.025 for `last`).

### Every table (script output, verbatim)

Validation, from `uv run python scripts/experiment_last_match.py <saved train report>` (script at commit 5343cf0):

```
base == train's validation report on 12 lines (n, RMSE, Poisson deviance, bias).
Validation (2025-26): n=84196, players=840; trained on 2024-25 (n train=77142)

=== base: extra columns none ===
                     group       model     n   rmse    mse  poisson_dev    bias
                       all    trees_v2 84196 1.9786 3.9147       1.6041  0.0020
                       all two_part_v2 84196 1.9766 3.9070       1.5955  0.0304
regulars (60+ min, last 4)    trees_v2 19295 3.1243 9.7610       2.8866 -0.0050
regulars (60+ min, last 4) two_part_v2 19295 3.1225 9.7502       2.8794  0.0348
                       GKP    trees_v2  9699 1.4362 2.0626       1.0055 -0.0452
                       GKP two_part_v2  9699 1.4331 2.0539       0.9814  0.0007
                       DEF    trees_v2 27579 2.1548 4.6432       1.9555 -0.0492
                       DEF two_part_v2 27579 2.1525 4.6333       1.9506 -0.0139
                       MID    trees_v2 37650 1.9311 3.7292       1.5009  0.0444
                       MID two_part_v2 37650 1.9282 3.7180       1.4912  0.0669
                       FWD    trees_v2  9268 2.1068 4.4385       1.6041  0.0319
                       FWD two_part_v2  9268 2.1101 4.4526       1.6048  0.0449
                       h=0    trees_v2 28905 1.9457 3.7857       1.4982 -0.0094
                       h=0 two_part_v2 28905 1.9448 3.7822       1.4947  0.0290
                       h=1    trees_v2 28065 1.9830 3.9322       1.6217  0.0025
                       h=1 two_part_v2 28065 1.9804 3.9219       1.6119  0.0312
                       h=2    trees_v2 27226 2.0084 4.0335       1.6983  0.0135
                       h=2 two_part_v2 27226 2.0060 4.0240       1.6856  0.0309
chosen trees_v2: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
chosen two_part_v2: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
P(plays): 200 iterations
          rows     n  log_loss    auc
      all rows 84196    0.3329 0.9249
minutes_l4 > 0 41683    0.5115 0.7446

=== last: extra columns ('minutes_last',) ===
                     group       model     n   rmse    mse  poisson_dev    bias
                       all    trees_v2 84196 1.9616 3.8479       1.5612  0.0068
                       all two_part_v2 84196 1.9594 3.8392       1.5556  0.0164
regulars (60+ min, last 4)    trees_v2 19295 3.1161 9.7099       2.8597  0.0335
regulars (60+ min, last 4) two_part_v2 19295 3.1143 9.6988       2.8549  0.0278
                       GKP    trees_v2  9699 1.4140 1.9993       0.9524 -0.0304
                       GKP two_part_v2  9699 1.4184 2.0119       0.9502 -0.0089
                       DEF    trees_v2 27579 2.1375 4.5690       1.9110 -0.0396
                       DEF two_part_v2 27579 2.1332 4.5504       1.9023 -0.0281
                       MID    trees_v2 37650 1.9127 3.6586       1.4605  0.0416
                       MID two_part_v2 37650 1.9127 3.6585       1.4565  0.0544
                       FWD    trees_v2  9268 2.0990 4.4058       1.5662  0.0424
                       FWD two_part_v2  9268 2.0902 4.3688       1.5597  0.0206
                       h=0    trees_v2 28905 1.9201 3.6868       1.4371 -0.0081
                       h=0 two_part_v2 28905 1.9198 3.6857       1.4377  0.0173
                       h=1    trees_v2 28065 1.9706 3.8834       1.5867  0.0087
                       h=1 two_part_v2 28065 1.9679 3.8724       1.5798  0.0152
                       h=2    trees_v2 27226 1.9956 3.9823       1.6666  0.0206
                       h=2 two_part_v2 27226 1.9919 3.9678       1.6557  0.0166
chosen trees_v2: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
chosen two_part_v2: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
P(plays): 200 iterations
          rows     n  log_loss    auc
      all rows 84196    0.3188 0.9321
minutes_l4 > 0 41683    0.4827 0.7797

last - base, MSE difference with 95% player bootstrap (1000 draws, seed 0):
                     group       model     n  mse_diff      lo      hi
                       all    trees_v2 84196   -0.0668 -0.0861 -0.0493
                       all two_part_v2 84196   -0.0678 -0.0847 -0.0509
regulars (60+ min, last 4)    trees_v2 19295   -0.0511 -0.0999  0.0033
regulars (60+ min, last 4) two_part_v2 19295   -0.0514 -0.0981 -0.0050
                       GKP    trees_v2  9699   -0.0633 -0.1056 -0.0250
                       GKP two_part_v2  9699   -0.0420 -0.0843 -0.0006
                       DEF    trees_v2 27579   -0.0742 -0.1032 -0.0461
                       DEF two_part_v2 27579   -0.0829 -0.1157 -0.0537
                       MID    trees_v2 37650   -0.0707 -0.1017 -0.0406
                       MID two_part_v2 37650   -0.0595 -0.0839 -0.0339
                       FWD    trees_v2  9268   -0.0326 -0.1040  0.0336
                       FWD two_part_v2  9268   -0.0837 -0.1296 -0.0399
                       h=0    trees_v2 28905   -0.0989 -0.1242 -0.0742
                       h=0 two_part_v2 28905   -0.0964 -0.1172 -0.0762
                       h=1    trees_v2 28065   -0.0488 -0.0710 -0.0269
                       h=1 two_part_v2 28065   -0.0495 -0.0706 -0.0286
                       h=2    trees_v2 27226   -0.0511 -0.0713 -0.0318
                       h=2 two_part_v2 27226   -0.0563 -0.0743 -0.0375

=== last+streak: extra columns ('minutes_last', 'start_streak') ===
                     group       model     n   rmse    mse  poisson_dev    bias
                       all    trees_v2 84196 1.9595 3.8396       1.5583  0.0018
                       all two_part_v2 84196 1.9580 3.8336       1.5542  0.0172
regulars (60+ min, last 4)    trees_v2 19295 3.1130 9.6908       2.8567  0.0131
regulars (60+ min, last 4) two_part_v2 19295 3.1108 9.6771       2.8494  0.0316
                       GKP    trees_v2  9699 1.4186 2.0124       0.9629 -0.0327
                       GKP two_part_v2  9699 1.4129 1.9963       0.9429 -0.0047
                       DEF    trees_v2 27579 2.1327 4.5484       1.8998 -0.0464
                       DEF two_part_v2 27579 2.1326 4.5481       1.9013 -0.0271
                       MID    trees_v2 37650 1.9129 3.6591       1.4605  0.0381
                       MID two_part_v2 37650 1.9100 3.6481       1.4545  0.0542
                       FWD    trees_v2  9268 2.0918 4.3757       1.5622  0.0337
                       FWD two_part_v2  9268 2.0937 4.3837       1.5665  0.0218
                       h=0    trees_v2 28905 1.9181 3.6792       1.4346 -0.0119
                       h=0 two_part_v2 28905 1.9184 3.6804       1.4333  0.0178
                       h=1    trees_v2 28065 1.9676 3.8714       1.5834  0.0044
                       h=1 two_part_v2 28065 1.9651 3.8616       1.5785  0.0182
                       h=2    trees_v2 27226 1.9943 3.9771       1.6636  0.0137
                       h=2 two_part_v2 27226 1.9918 3.9673       1.6576  0.0157
chosen trees_v2: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
chosen two_part_v2: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
P(plays): 200 iterations
          rows     n  log_loss    auc
      all rows 84196    0.3178 0.9326
minutes_l4 > 0 41683    0.4808 0.7820

last+streak - base, MSE difference with 95% player bootstrap (1000 draws, seed 0):
                     group       model     n  mse_diff      lo      hi
                       all    trees_v2 84196   -0.0751 -0.0934 -0.0574
                       all two_part_v2 84196   -0.0734 -0.0905 -0.0571
regulars (60+ min, last 4)    trees_v2 19295   -0.0702 -0.1159 -0.0228
regulars (60+ min, last 4) two_part_v2 19295   -0.0731 -0.1177 -0.0276
                       GKP    trees_v2  9699   -0.0502 -0.0925 -0.0123
                       GKP two_part_v2  9699   -0.0576 -0.1009 -0.0186
                       DEF    trees_v2 27579   -0.0947 -0.1236 -0.0681
                       DEF two_part_v2 27579   -0.0853 -0.1173 -0.0567
                       MID    trees_v2 37650   -0.0702 -0.0980 -0.0407
                       MID two_part_v2 37650   -0.0699 -0.0942 -0.0460
                       FWD    trees_v2  9268   -0.0628 -0.1369  0.0040
                       FWD two_part_v2  9268   -0.0688 -0.1175 -0.0147
                       h=0    trees_v2 28905   -0.1066 -0.1316 -0.0835
                       h=0 two_part_v2 28905   -0.1017 -0.1232 -0.0816
                       h=1    trees_v2 28065   -0.0608 -0.0838 -0.0382
                       h=1 two_part_v2 28065   -0.0604 -0.0793 -0.0398
                       h=2    trees_v2 27226   -0.0564 -0.0774 -0.0348
                       h=2 two_part_v2 27226   -0.0567 -0.0749 -0.0371

=== two_part_v1 (for step 2's switch; not judged) ===
                     group       model     n   rmse    mse  poisson_dev    bias
                       all two_part_v1 84196 1.9832 3.9331       1.6092 -0.0525
regulars (60+ min, last 4) two_part_v1 19295 3.1387 9.8515       2.9236 -0.1954
                       GKP two_part_v1  9699 1.4331 2.0539       0.9814  0.0007
                       DEF two_part_v1 27579 2.1657 4.6901       1.9860 -0.1691
                       MID two_part_v1 37650 1.9324 3.7341       1.4959 -0.0042
                       FWD two_part_v1  9268 2.1108 4.4556       1.6054  0.0420
                       h=0 two_part_v1 28905 1.9531 3.8144       1.5069 -0.0540
                       h=1 two_part_v1 28065 1.9870 3.9480       1.6262 -0.0518
                       h=2 two_part_v1 27226 2.0109 4.0438       1.7003 -0.0518
chosen two_part_v1: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}

=== trees_v2 bias per position: change from base, 95% player bootstrap (reported, not judged) ===
    variant position     n  players  bias_base  bias_var  change      lo     hi
       last      GKP  9699       97    -0.0452   -0.0304  0.0148  0.0034 0.0266
       last      DEF 27579      270    -0.0492   -0.0396  0.0096 -0.0001 0.0187
       last      MID 37650      379     0.0444    0.0416 -0.0027 -0.0099 0.0043
       last      FWD  9268       94     0.0319    0.0424  0.0105 -0.0113 0.0326
last+streak      GKP  9699       97    -0.0452   -0.0327  0.0125 -0.0008 0.0248
last+streak      DEF 27579      270    -0.0492   -0.0464  0.0028 -0.0058 0.0103
last+streak      MID 37650      379     0.0444    0.0381 -0.0062 -0.0142 0.0007
last+streak      FWD  9268       94     0.0319    0.0337  0.0018 -0.0217 0.0258

=== trees_v2 bias per position, decision_gw <= 19 and after (reported, not judged) ===
position                    GKP     DEF     MID     FWD
variant     decision_gw                                
base        <= 19       -0.0262 -0.0827  0.0127  0.0872
            > 19        -0.0627 -0.0182  0.0730 -0.0177
last        <= 19       -0.0200 -0.0764  0.0094  0.0998
            > 19        -0.0401 -0.0055  0.0708 -0.0091
last+streak <= 19       -0.0226 -0.0828  0.0040  0.0940
            > 19        -0.0420 -0.0126  0.0691 -0.0204
position        GKP      DEF      MID     FWD
decision_gw                                  
<= 19        4641.0  13275.0  17889.0  4380.0
> 19         5058.0  14304.0  19761.0  4888.0

=== points if he plays, scored alone on rows with actual_minutes > 0 (step 2; not judged) ===
group                     model     n    mse    bias
  all                      S v1 32345 8.4135 -0.2169
  all        base: S ex DC + DC 32345 8.2892 -0.0099
  all        last: S ex DC + DC 32345 8.2850 -0.0245
  all last+streak: S ex DC + DC 32345 8.2830 -0.0220
  GKP                      S v1  2169 7.2580 -0.0747
  GKP        base: S ex DC + DC  2169 7.2580 -0.0747
  GKP        last: S ex DC + DC  2169 7.3093 -0.0827
  GKP last+streak: S ex DC + DC  2169 7.2326 -0.0656
  DEF                      S v1 11168 9.5431 -0.4719
  DEF        base: S ex DC + DC 11168 9.2842 -0.1032
  DEF        last: S ex DC + DC 11168 9.2776 -0.1229
  DEF last+streak: S ex DC + DC 11168 9.2959 -0.1218
  MID                      S v1 14985 7.5917 -0.1414
  MID        base: S ex DC + DC 14985 7.5178  0.0290
  MID        last: S ex DC + DC 14985 7.5171  0.0206
  MID last+streak: S ex DC + DC 14985 7.4991  0.0213
  FWD                      S v1  4023 8.9618  0.1328
  FWD        base: S ex DC + DC  4023 8.9563  0.1396
  FWD        last: S ex DC + DC  4023 8.9156  0.1124
  FWD last+streak: S ex DC + DC  4023 8.9573  0.1174

THE RULE (fixed in tasks/003b before any result on 2025-26)

-- last
1. trees_v2 MSE: base 3.9147, variant 3.8479; variant - base -0.0668, 95% interval [-0.0861, -0.0493]: PASS
2. two_part_v2 MSE: base 3.9070, variant 3.8392 (compared to 3 decimals): PASS
3. trees_v2 bias per position, size <= 0.05 or <= base's + 0.02:
     GKP: base -0.0452, variant -0.0304  ok
     DEF: base -0.0492, variant -0.0396  ok
     MID: base +0.0444, variant +0.0416  ok
     FWD: base +0.0319, variant +0.0424  ok
   PASS
   -> PASSES validation.

-- last+streak
1. trees_v2 MSE: base 3.9147, variant 3.8396; variant - base -0.0751, 95% interval [-0.0934, -0.0574]: PASS
2. two_part_v2 MSE: base 3.9070, variant 3.8336 (compared to 3 decimals): PASS
3. trees_v2 bias per position, size <= 0.05 or <= base's + 0.02:
     GKP: base -0.0452, variant -0.0327  ok
     DEF: base -0.0492, variant -0.0464  ok
     MID: base +0.0444, variant +0.0381  ok
     FWD: base +0.0319, variant +0.0337  ok
   PASS
   -> PASSES validation.

last+streak - last (MSE, 95% interval):
   trees_v2: -0.0083 [-0.0191, +0.0013]
   two_part_v2: -0.0056 [-0.0171, +0.0065]
   streak adds on top of last (better on one, not clearly worse on the other): False
```

Test season (`--test`; run once):

```
=== TEST SEASON 2026-27, decision_gw and gameweek <= 15: n=25766, players=679; trees_v2 trained on 2024-25, 2025-26 ===
  a. base: MSE 4.6256
  a. last: MSE 4.5695
  a. last - base: -0.0561, 95% interval [-0.0828, -0.0275]
  b. deadlines used (decision_gw with a snapshot from before them): [4, 12, 13, 14, 15]; n=3359, players=679
  b. base_avail: MSE 4.3719   (without the flag: 4.5465)
  b. last_avail: MSE 4.3745   (without the flag: 4.4928)
  b. trees_v2_avail, last - base: +0.0025, 95% interval [-0.0553, +0.0611]
  b. same rows WITHOUT the flag (trees_v2), last - base: -0.0537, 95% interval [-0.1187, +0.0113]
  NOTE: b's difference is 0 or above: say so first in the write-up.
  dropped by a: False; dropped by b: False
```

### Step 2: v3 saved in the background (`minutes_last` only)

Erik's decision 2026-12-16. `start_streak` was removed again. `train` now writes `trees_v3` and
`two_part_v3` (each with `_avail`) instead of the v2 pair: v2 plus `minutes_last` in the trees,
S and P, with v3's own P sized on its validation log loss. v1 keeps its own P and S, and
`trees_v1_avail` is still written last. The v3 two-part rows carry `pred_points_if_plays` (S
without DC points + expected DC points), so P = `pred_points / pred_points_if_plays` holds for
them.

**The app and the transfer advice stay on v1.** A first build moved "if he plays" and the advice's
P to `two_part_v3_avail` while the main points stayed on v1. The two models disagree about who
plays (Ajer after a missed match: v1 3.61 points, P 67%; v3 2.32 points, P 51%), so the advice
paired v1's high points with v3's low P, and bench cover rewarded him for being unlikely to play
(Davis -> Ajer rose from +2.00 to +3.17). "If he plays" also fell more than 0.25 below the main
prediction in 23 cases instead of 9. If v3 is adopted, the main points, "if he plays" and P must
all move together.

Checks: `train`'s validation scores for `trees_v3` and `two_part_v3` equal step 1's `last`
(differences of 0.001 on 3 of 12 cells are rounding of already rounded numbers); v1 and baseline
validation lines and live `pred_points` (2,049 rows each) are identical before and after.

Test season 2026-27 as `train` prints it (n=25,766; not tuned on):

| Model | RMSE | Poisson dev. | bias |
|---|---|---|---|
| `trees_v1_avail` | 2.138 | 1.195 | -0.046 |
| `trees_v3_avail` | 2.134 | 1.192 | -0.028 |
| `two_part_v1_avail` | 2.145 | 1.199 | -0.041 |
| `two_part_v3_avail` | 2.132 | 1.186 | -0.045 |

2026-12-20, task 003c: the app and the transfer advice now use v3.

2026-12-20, task 003d: the main points are now `two_part_v3_avail` too (same score as the trees, one model for points, "if he plays" and P).


## Schedule-adjusted ratings, 005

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


## Walk-forward, 017

Experiment, nothing ships: no prediction, table or `train` output changed. Code:
`src/real_fpl/model/walk_forward.py`, `scripts/walk_forward.py`, tests in `tests/test_walk_forward.py`.
The code, the tests and the verdict rules were committed (470a94e) before any walk-forward result
was seen; no rule, limit or setting was changed afterwards, and no bug was found after the results.
Only a label was corrected later: the second interval resamples by the gameweek of the match, as the
spec asks, but was first printed as "by match". No number changed.

Method as in the spec: a fit at deadline t uses the earlier seasons (2024-25; 2024-25 + 2025-26) and
this season's rows with `gameweek < t`; frozen = the GW2 fit, every 4 = GW2, 6, 10, ..., weekly = every
deadline (51 fits of 3 models, 37 on 2025-26 and 14 on 2026-27, all with one set of settings:
`trees_v1` poisson/200 trees; `trees_v3` poisson/200 trees, k=5, P of 200 iterations). 2026-27 only
through GW15 (decision_gw and gameweek), n = 25,766. Run on the laptop with 7 processes x 2 threads;
about 3 minutes for the 51 fits (the one timed fit: 9 s; estimate printed first: about 2 min), plus
about 2 minutes for the frozen check and `train.run`.

**Frozen equals `train`**: `trees_v1` and `trees_v3` frozen have the same n, RMSE, Poisson deviance and
bias as `train`'s validation report (n = 84,196) and test report (n = 25,766); they agree to 6
decimals (printed in the run log), so the check was passed before the full run.

### Verdicts

Question 1, weekly minus frozen, MSE, both 95% intervals (player / gameweek), by the rule from the spec:

| model | season | difference | by player | by gameweek | verdict |
|---|---|---|---|---|---|
| trees_v1 | 2025-26 | -0.0364 | [-0.0627, -0.0136] | [-0.0614, -0.0104] | refitting helps |
| trees_v1 | 2026-27 | -0.0129 | [-0.0383, +0.0081] | [-0.0386, +0.0153] | can't tell |
| trees_v3 | 2025-26 | -0.0159 | [-0.0338, +0.0015] | [-0.0371, +0.0070] | can't tell |
| trees_v3 | 2026-27 | -0.0379 | [-0.0604, -0.0165] | [-0.0803, -0.0047] | refitting helps |
| trees_v3_without | 2025-26 | -0.0169 | [-0.0337, +0.0000] | [-0.0370, +0.0055] | can't tell |
| trees_v3_without | 2026-27 | -0.0331 | [-0.0553, -0.0102] | [-0.0643, -0.0034] | refitting helps |

Every 4 minus frozen and weekly minus every 4 are in the report below. "Every 4 is enough" (weekly
minus every 4 = "no real difference") holds for every model on both seasons, but the rule is lenient
here: every interval for weekly minus every 4 lies within +-0.03, even where it excludes 0
(`trees_v1` 2025-26: -0.0124, both intervals wholly below 0).

**What decides: `trees_v1` on 2026-27 is "can't tell"**. By the table in the spec the proposal is: the
current test stays; look again after the season, once 016a has used GW16 on. Erik takes the final
decision. The others do **not** agree with it: `trees_v1` on 2025-26 says "refitting helps"
(but 2025-26 leans towards frozen: see the caveat in the spec, so a gain there is believable), and
`trees_v3` and `trees_v3_without` on 2026-27 say "refitting helps". All six point estimates are
negative (weekly better), between -0.013 and -0.038. 2026-27 has only 14 gameweeks to resample, so
its by-gameweek interval is rough.

Question 2 (`minutes_last`, `trees_v3` minus `trees_v3_without`): 2025-26: frozen -0.0668 ("better"),
weekly -0.0658 ("better"), change +0.0010; 2026-27: frozen -0.0561 ("better"), weekly -0.0609
("better"), change -0.0048. The verdicts agree on both seasons. `minutes_last` was a clear gain,
so agreement shows only that walk-forward sees a clear effect, not that it judges close calls the
same way. The interval widths are 0.033-0.058 under both schedules, so the schedule does not change
how well a gain of this size is measured.

### Did our expectations hold?

- "Little gain for v3": held on 2025-26 (-0.016, can't tell), not on 2026-27 (-0.038, helps).
- "A gain grows through the season on 2025-26": no. By phase (weekly minus frozen) `trees_v1` is
  -0.060, -0.006, -0.048 and `trees_v3` -0.013, -0.005, -0.031 (GW2-13, 14-26, 27-38): not growing, and
  the deadline-by-deadline curve is noisy (weekly better at 27 of 37 deadlines for v1, 26 for v3).
  On 2026-27 v3's phases are -0.034 and -0.042; v1's -0.022 and -0.003.
- "A larger gain for `trees_v1` than v3 on 2025-26": yes (-0.036 against -0.016), and the reason is the
  one written down: `trees_v1`'s bias for DEF is -0.197 frozen (about -0.2 in every part of the
  season) and -0.059 weekly (-0.118, -0.044, -0.019 by part), because only rows of the new season
  teach it DC points.

Full report (`scripts/walk_forward.py`, the table of scores per schedule, question 1 with intervals,
the curves, DC and question 2, for each season; the per-deadline rows of `trees_v3_without` are
left out):

```
====================================================================================================
SEASON 2025-26
====================================================================================================

-- 1. scores per schedule (n, rmse, mse, poisson_dev, bias)

trees_v1
schedule                     group     n   rmse    mse  poisson_dev    bias
  frozen                       all 84196 1.9881 3.9525       1.6252 -0.0775
  frozen                       GKP  9699 1.4362 2.0626       1.0055 -0.0452
  frozen                       DEF 27579 2.1733 4.7232       2.0054 -0.1970
  frozen                       MID 37650 1.9377 3.7548       1.5115 -0.0246
  frozen                       FWD  9268 2.1072 4.4402       1.6043  0.0292
  frozen regulars (minutes_l4>=60) 19295 3.1448 9.8899       2.9405 -0.2216
  frozen                       h=0 28905 1.9576 3.8323       1.5188 -0.0893
  frozen                       h=1 28065 1.9923 3.9691       1.6434 -0.0768
  frozen                       h=2 27226 2.0157 4.0631       1.7195 -0.0658
 every 4                       all 84196 1.9820 3.9285       1.6070 -0.0143
 every 4                       GKP  9699 1.4270 2.0363       0.9818 -0.0132
 every 4                       DEF 27579 2.1616 4.6727       1.9734 -0.0740
 every 4                       MID 37650 1.9356 3.7464       1.4986  0.0258
 every 4                       FWD  9268 2.1057 4.4339       1.6114 -0.0001
 every 4 regulars (minutes_l4>=60) 19295 3.1323 9.8114       2.9049 -0.0330
 every 4                       h=0 28905 1.9495 3.8007       1.5002 -0.0251
 every 4                       h=1 28065 1.9855 3.9423       1.6231 -0.0139
 every 4                       h=2 27226 2.0124 4.0499       1.7039 -0.0031
  weekly                       all 84196 1.9789 3.9161       1.5991 -0.0088
  weekly                       GKP  9699 1.4220 2.0222       0.9769 -0.0100
  weekly                       DEF 27579 2.1583 4.6582       1.9650 -0.0594
  weekly                       MID 37650 1.9331 3.7370       1.4916  0.0275
  weekly                       FWD  9268 2.1018 4.4176       1.5981 -0.0043
  weekly regulars (minutes_l4>=60) 19295 3.1298 9.7959       2.8970 -0.0028
  weekly                       h=0 28905 1.9455 3.7851       1.4903 -0.0199
  weekly                       h=1 28065 1.9843 3.9373       1.6171 -0.0083
  weekly                       h=2 27226 2.0083 4.0334       1.6961  0.0024

trees_v3
schedule                     group     n   rmse    mse  poisson_dev    bias
  frozen                       all 84196 1.9616 3.8479       1.5612  0.0068
  frozen                       GKP  9699 1.4140 1.9993       0.9524 -0.0304
  frozen                       DEF 27579 2.1375 4.5690       1.9110 -0.0396
  frozen                       MID 37650 1.9127 3.6586       1.4605  0.0416
  frozen                       FWD  9268 2.0990 4.4058       1.5662  0.0424
  frozen regulars (minutes_l4>=60) 19295 3.1161 9.7099       2.8597  0.0335
  frozen                       h=0 28905 1.9201 3.6868       1.4371 -0.0081
  frozen                       h=1 28065 1.9706 3.8834       1.5867  0.0087
  frozen                       h=2 27226 1.9956 3.9823       1.6666  0.0206
 every 4                       all 84196 1.9576 3.8322       1.5525  0.0039
 every 4                       GKP  9699 1.4073 1.9805       0.9447 -0.0134
 every 4                       DEF 27579 2.1313 4.5424       1.8988 -0.0290
 every 4                       MID 37650 1.9095 3.6461       1.4499  0.0321
 every 4                       FWD  9268 2.1006 4.4127       1.5746  0.0056
 every 4 regulars (minutes_l4>=60) 19295 3.1108 9.6772       2.8467  0.0340
 every 4                       h=0 28905 1.9153 3.6685       1.4270 -0.0059
 every 4                       h=1 28065 1.9653 3.8625       1.5760  0.0028
 every 4                       h=2 27226 1.9937 3.9747       1.6614  0.0155
  weekly                       all 84196 1.9576 3.8321       1.5519  0.0056
  weekly                       GKP  9699 1.4090 1.9851       0.9456 -0.0133
  weekly                       DEF 27579 2.1327 4.5485       1.9017 -0.0215
  weekly                       MID 37650 1.9091 3.6447       1.4470  0.0310
  weekly                       FWD  9268 2.0962 4.3941       1.5717  0.0025
  weekly regulars (minutes_l4>=60) 19295 3.1087 9.6637       2.8449  0.0432
  weekly                       h=0 28905 1.9156 3.6696       1.4265 -0.0036
  weekly                       h=1 28065 1.9643 3.8587       1.5738  0.0040
  weekly                       h=2 27226 1.9943 3.9770       1.6625  0.0168

trees_v3_without
schedule                     group     n   rmse    mse  poisson_dev    bias
  frozen                       all 84196 1.9786 3.9147       1.6041  0.0020
  frozen                       GKP  9699 1.4362 2.0626       1.0055 -0.0452
  frozen                       DEF 27579 2.1548 4.6432       1.9555 -0.0492
  frozen                       MID 37650 1.9311 3.7292       1.5009  0.0444
  frozen                       FWD  9268 2.1068 4.4385       1.6041  0.0319
  frozen regulars (minutes_l4>=60) 19295 3.1243 9.7610       2.8866 -0.0050
  frozen                       h=0 28905 1.9457 3.7857       1.4982 -0.0094
  frozen                       h=1 28065 1.9830 3.9322       1.6217  0.0025
  frozen                       h=2 27226 2.0084 4.0335       1.6983  0.0135
 every 4                       all 84196 1.9788 3.9155       1.5982  0.0087
 every 4                       GKP  9699 1.4272 2.0370       0.9821 -0.0123
 every 4                       DEF 27579 2.1559 4.6480       1.9549 -0.0248
 every 4                       MID 37650 1.9301 3.7254       1.4918  0.0383
 every 4                       FWD  9268 2.1152 4.4743       1.6137  0.0102
 every 4 regulars (minutes_l4>=60) 19295 3.1279 9.7835       2.8873  0.0368
 every 4                       h=0 28905 1.9473 3.7918       1.4957 -0.0018
 every 4                       h=1 28065 1.9823 3.9294       1.6137  0.0082
 every 4                       h=2 27226 2.0081 4.0324       1.6911  0.0203
  weekly                       all 84196 1.9743 3.8978       1.5897  0.0090
  weekly                       GKP  9699 1.4230 2.0250       0.9795 -0.0100
  weekly                       DEF 27579 2.1509 4.6263       1.9453 -0.0207
  weekly                       MID 37650 1.9262 3.7103       1.4826  0.0364
  weekly                       FWD  9268 2.1099 4.4515       1.6055  0.0059
  weekly regulars (minutes_l4>=60) 19295 3.1196 9.7318       2.8726  0.0480
  weekly                       h=0 28905 1.9417 3.7703       1.4863 -0.0014
  weekly                       h=1 28065 1.9787 3.9151       1.6051  0.0089
  weekly                       h=2 27226 2.0038 4.0153       1.6836  0.0201

-- 2. QUESTION 1: MSE difference (new - base), 95% intervals by player and by gameweek
trees_v1          weekly - frozen    -0.0364  by player [-0.0627, -0.0136]  by gameweek [-0.0614, -0.0104]  -> refitting helps
trees_v1          every 4 - frozen   -0.0240  by player [-0.0473, -0.0030]  by gameweek [-0.0462, -0.0004]  -> refitting helps
trees_v1          weekly - every 4   -0.0124  by player [-0.0240, -0.0012]  by gameweek [-0.0238, -0.0010]  -> no real difference
trees_v3          weekly - frozen    -0.0159  by player [-0.0338, +0.0015]  by gameweek [-0.0371, +0.0070]  -> can't tell
trees_v3          every 4 - frozen   -0.0157  by player [-0.0321, +0.0013]  by gameweek [-0.0343, +0.0042]  -> can't tell
trees_v3          weekly - every 4   -0.0002  by player [-0.0089, +0.0083]  by gameweek [-0.0084, +0.0086]  -> no real difference
trees_v3_without  weekly - frozen    -0.0169  by player [-0.0337, +0.0000]  by gameweek [-0.0370, +0.0055]  -> can't tell
trees_v3_without  every 4 - frozen   +0.0008  by player [-0.0169, +0.0178]  by gameweek [-0.0197, +0.0225]  -> no real difference
trees_v3_without  weekly - every 4   -0.0177  by player [-0.0262, -0.0092]  by gameweek [-0.0257, -0.0095]  -> no real difference

-- 3. curve trees_v1: per deadline (weekly better in 27 of 37)
 deadline    n  frozen  weekly    diff
        2 2070  4.6914  4.6914  0.0000
        3 2115  4.0609  4.0252 -0.0357
        4 2136  4.0518  3.9625 -0.0893
        5 2220  3.7485  3.6595 -0.0890
        6 2223  4.1170  3.9843 -0.1327
        7 2226  4.2351  4.1971 -0.0379
        8 2229  4.1894  4.0915 -0.0980
        9 2235  4.1983  4.1445 -0.0538
       10 2238  4.3184  4.2756 -0.0428
       11 2241  4.3745  4.3279 -0.0466
       12 2256  4.4762  4.5082  0.0320
       13 2265  4.3724  4.2562 -0.1162
       14 2265  4.5267  4.4811 -0.0456
       15 2274  4.3036  4.2536 -0.0500
       16 2277  4.3840  4.4277  0.0437
       17 2280  4.4373  4.5046  0.0673
       18 2310  4.3462  4.3232 -0.0230
       19 2325  4.0540  4.0351 -0.0189
       20 2340  3.7483  3.7252 -0.0231
       21 2370  3.7152  3.6771 -0.0382
       22 2385  3.8280  3.8683  0.0403
       23 2397  3.8520  3.7965 -0.0555
       24 2486  3.6653  3.6717  0.0064
       25 2511  3.5885  3.6058  0.0173
       26 2530  3.6209  3.6156 -0.0053
       27 2451  3.6071  3.5901 -0.0169
       28 2454  3.6190  3.5220 -0.0971
       29 2296  3.7018  3.5436 -0.1582
       30 2299  3.8582  3.7679 -0.0903
       31 2552  3.8576  3.8974  0.0398
       32 2475  3.7374  3.7553  0.0180
       33 2478  3.4937  3.4826 -0.0111
       34 2321  3.5941  3.5066 -0.0875
       35 2572  3.5741  3.4505 -0.1236
       36 2578  3.5427  3.4906 -0.0520
       37 1676  3.3250  3.3824  0.0574
       38  840  3.3685  3.3640 -0.0045
deadlines     n  frozen  weekly  weekly - frozen
   GW2-13 26454  4.2355  4.1761          -0.0595
  GW14-26 30750  3.9944  3.9880          -0.0064
  GW27-38 26992  3.6275  3.5795          -0.0480

-- 3. curve trees_v3: per deadline (weekly better in 26 of 37)
 deadline    n  frozen  weekly    diff
        2 2070  4.7274  4.7274  0.0000
        3 2115  3.9976  4.0465  0.0489
        4 2136  3.9851  3.9817 -0.0034
        5 2220  3.7572  3.6252 -0.1320
        6 2223  4.0203  3.9538 -0.0665
        7 2226  4.0986  4.0696 -0.0291
        8 2229  4.0599  4.0266 -0.0333
        9 2235  3.9955  3.9838 -0.0117
       10 2238  4.1286  4.1136 -0.0150
       11 2241  4.1935  4.2573  0.0638
       12 2256  4.3985  4.4673  0.0688
       13 2265  4.2703  4.2219 -0.0484
       14 2265  4.3359  4.3434  0.0075
       15 2274  4.2655  4.2533 -0.0121
       16 2277  4.2800  4.3546  0.0746
       17 2280  4.5002  4.4274 -0.0729
       18 2310  4.1462  4.1361 -0.0102
       19 2325  3.8096  3.8028 -0.0067
       20 2340  3.6111  3.6604  0.0494
       21 2370  3.5830  3.5999  0.0168
       22 2385  3.7485  3.7091 -0.0394
       23 2397  3.6341  3.6264 -0.0077
       24 2486  3.5830  3.5040 -0.0790
       25 2511  3.4545  3.4886  0.0340
       26 2530  3.5563  3.5392 -0.0171
       27 2451  3.5272  3.5079 -0.0193
       28 2454  3.4506  3.4412 -0.0094
       29 2296  3.5111  3.4698 -0.0413
       30 2299  3.8207  3.7883 -0.0324
       31 2552  3.8297  3.7688 -0.0608
       32 2475  3.6901  3.6598 -0.0303
       33 2478  3.3362  3.3155 -0.0207
       34 2321  3.4420  3.3886 -0.0535
       35 2572  3.5062  3.4951 -0.0111
       36 2578  3.5091  3.4326 -0.0765
       37 1676  3.2823  3.3056  0.0233
       38  840  3.3234  3.3351  0.0117
deadlines     n  frozen  weekly  weekly - frozen
   GW2-13 26454  4.1342  4.1208          -0.0134
  GW14-26 30750  3.8743  3.8691          -0.0051
  GW27-38 26992  3.5373  3.5068          -0.0305

-- 3. curve trees_v3_without: per deadline (weekly better in 22 of 37)  (per-deadline rows left out here; the phase rows follow)
deadlines     n  frozen  weekly  weekly - frozen
   GW2-13 26454  4.1946  4.1618          -0.0328
  GW14-26 30750  3.9740  3.9800           0.0060
  GW27-38 26992  3.5728  3.5455          -0.0274

-- 4. DC: trees_v1 bias for DEF on 2025-26, frozen vs weekly
all DEF: {'frozen': -0.197, 'every 4': -0.074, 'weekly': -0.0594}
deadlines     n  frozen  weekly  weekly - frozen
   GW2-13  8742 -0.2172 -0.1177           0.0996
  GW14-26 10104 -0.1907 -0.0442           0.1466
  GW27-38  8733 -0.1840 -0.0187           0.1653

-- 5. QUESTION 2: trees_v3 - trees_v3_without (MSE)
frozen  -0.0668  by player [-0.0861, -0.0493] (width 0.0368)  by gameweek [-0.0853, -0.0473] (width 0.0380)  -> better
weekly  -0.0658  by player [-0.0827, -0.0494] (width 0.0333)  by gameweek [-0.0840, -0.0468] (width 0.0372)  -> better
change (weekly's difference minus frozen's): +0.0010; verdicts agree: True

====================================================================================================
SEASON 2026-27
====================================================================================================

-- 1. scores per schedule (n, rmse, mse, poisson_dev, bias)

trees_v1
schedule                     group     n   rmse     mse  poisson_dev    bias
  frozen                       all 25766 2.1437  4.5955       1.8748 -0.0298
  frozen                       GKP  2850 1.6218  2.6304       0.9746 -0.0883
  frozen                       DEF  8404 2.2464  5.0463       2.1817 -0.0352
  frozen                       MID 11473 2.1253  4.5170       1.8450 -0.0087
  frozen                       FWD  3039 2.3427  5.4882       1.9828 -0.0392
  frozen regulars (minutes_l4>=60)  7030 3.1773 10.0951       2.9287 -0.1437
  frozen                       h=0  9267 2.1067  4.4381       1.7340 -0.0379
  frozen                       h=1  8588 2.1435  4.5945       1.8841 -0.0261
  frozen                       h=2  7911 2.1866  4.7811       2.0296 -0.0242
 every 4                       all 25766 2.1431  4.5928       1.8721 -0.0300
 every 4                       GKP  2850 1.6186  2.6197       0.9631 -0.0782
 every 4                       DEF  8404 2.2485  5.0559       2.1903 -0.0325
 every 4                       MID 11473 2.1238  4.5106       1.8383 -0.0135
 every 4                       FWD  3039 2.3394  5.4728       1.9721 -0.0401
 every 4 regulars (minutes_l4>=60)  7030 3.1790 10.1058       2.9297 -0.1266
 every 4                       h=0  9267 2.1035  4.4249       1.7265 -0.0381
 every 4                       h=1  8588 2.1437  4.5953       1.8853 -0.0266
 every 4                       h=2  7911 2.1879  4.7868       2.0283 -0.0243
  weekly                       all 25766 2.1407  4.5826       1.8710 -0.0245
  weekly                       GKP  2850 1.6163  2.6124       0.9600 -0.0733
  weekly                       DEF  8404 2.2476  5.0517       2.1918 -0.0332
  weekly                       MID 11473 2.1196  4.4925       1.8327 -0.0049
  weekly                       FWD  3039 2.3394  5.4730       1.9827 -0.0288
  weekly regulars (minutes_l4>=60)  7030 3.1728 10.0667       2.9202 -0.1111
  weekly                       h=0  9267 2.1021  4.4186       1.7271 -0.0351
  weekly                       h=1  8588 2.1398  4.5787       1.8837 -0.0199
  weekly                       h=2  7911 2.1861  4.7788       2.0257 -0.0172

trees_v3
schedule                     group     n   rmse     mse  poisson_dev    bias
  frozen                       all 25766 2.1376  4.5695       1.8392 -0.0135
  frozen                       GKP  2850 1.6215  2.6293       0.9430 -0.0972
  frozen                       DEF  8404 2.2396  5.0156       2.1466 -0.0077
  frozen                       MID 11473 2.1179  4.4856       1.8098  0.0061
  frozen                       FWD  3039 2.3391  5.4715       1.9412 -0.0253
  frozen regulars (minutes_l4>=60)  7030 3.1868 10.1560       2.9347 -0.1136
  frozen                       h=0  9267 2.0815  4.3327       1.6586 -0.0155
  frozen                       h=1  8588 2.1439  4.5962       1.8645 -0.0151
  frozen                       h=2  7911 2.1949  4.8177       2.0234 -0.0094
 every 4                       all 25766 2.1307  4.5397       1.8297 -0.0138
 every 4                       GKP  2850 1.6060  2.5794       0.9250 -0.0830
 every 4                       DEF  8404 2.2335  4.9883       2.1435 -0.0049
 every 4                       MID 11473 2.1120  4.4604       1.7997  0.0025
 every 4                       FWD  3039 2.3317  5.4368       1.9236 -0.0353
 every 4 regulars (minutes_l4>=60)  7030 3.1731 10.0688       2.9072 -0.0934
 every 4                       h=0  9267 2.0760  4.3097       1.6503 -0.0142
 every 4                       h=1  8588 2.1345  4.5563       1.8533 -0.0171
 every 4                       h=2  7911 2.1889  4.7911       2.0142 -0.0100
  weekly                       all 25766 2.1288  4.5316       1.8278 -0.0139
  weekly                       GKP  2850 1.6048  2.5755       0.9173 -0.0783
  weekly                       DEF  8404 2.2301  4.9734       2.1388 -0.0096
  weekly                       MID 11473 2.1108  4.4556       1.7966  0.0039
  weekly                       FWD  3039 2.3305  5.4313       1.9393 -0.0322
  weekly regulars (minutes_l4>=60)  7030 3.1704 10.0514       2.9053 -0.0864
  weekly                       h=0  9267 2.0796  4.3247       1.6547 -0.0151
  weekly                       h=1  8588 2.1282  4.5293       1.8464 -0.0138
  weekly                       h=2  7911 2.1855  4.7764       2.0103 -0.0125

trees_v3_without
schedule                     group     n   rmse     mse  poisson_dev    bias
  frozen                       all 25766 2.1507  4.6256       1.8805 -0.0099
  frozen                       GKP  2850 1.6338  2.6693       0.9775 -0.0977
  frozen                       DEF  8404 2.2593  5.1045       2.1958  0.0040
  frozen                       MID 11473 2.1231  4.5076       1.8353  0.0023
  frozen                       FWD  3039 2.3624  5.5810       2.0258 -0.0121
  frozen regulars (minutes_l4>=60)  7030 3.1937 10.1997       2.9558 -0.1262
  frozen                       h=0  9267 2.1101  4.4524       1.7354 -0.0149
  frozen                       h=1  8588 2.1517  4.6300       1.8931 -0.0087
  frozen                       h=2  7911 2.1963  4.8237       2.0366 -0.0053
 every 4                       all 25766 2.1461  4.6057       1.8723 -0.0127
 every 4                       GKP  2850 1.6259  2.6436       0.9692 -0.0812
 every 4                       DEF  8404 2.2520  5.0715       2.1876  0.0027
 every 4                       MID 11473 2.1225  4.5049       1.8332 -0.0032
 every 4                       FWD  3039 2.3533  5.5381       1.9949 -0.0268
 every 4 regulars (minutes_l4>=60)  7030 3.1866 10.1547       2.9416 -0.1038
 every 4                       h=0  9267 2.1033  4.4241       1.7246 -0.0168
 every 4                       h=1  8588 2.1470  4.6097       1.8864 -0.0125
 every 4                       h=2  7911 2.1941  4.8140       2.0301 -0.0081
  weekly                       all 25766 2.1430  4.5925       1.8687 -0.0077
  weekly                       GKP  2850 1.6217  2.6300       0.9645 -0.0761
  weekly                       DEF  8404 2.2474  5.0509       2.1835  0.0038
  weekly                       MID 11473 2.1208  4.4976       1.8289  0.0043
  weekly                       FWD  3039 2.3502  5.5234       1.9970 -0.0210
  weekly regulars (minutes_l4>=60)  7030 3.1793 10.1079       2.9264 -0.0891
  weekly                       h=0  9267 2.1040  4.4268       1.7252 -0.0141
  weekly                       h=1  8588 2.1454  4.6027       1.8872 -0.0086
  weekly                       h=2  7911 2.1853  4.7754       2.0169  0.0007

-- 2. QUESTION 1: MSE difference (new - base), 95% intervals by player and by gameweek
trees_v1          weekly - frozen    -0.0129  by player [-0.0383, +0.0081]  by gameweek [-0.0386, +0.0153]  -> can't tell
trees_v1          every 4 - frozen   -0.0027  by player [-0.0249, +0.0166]  by gameweek [-0.0282, +0.0262]  -> no real difference
trees_v1          weekly - every 4   -0.0102  by player [-0.0245, +0.0045]  by gameweek [-0.0226, +0.0006]  -> no real difference
trees_v3          weekly - frozen    -0.0379  by player [-0.0604, -0.0165]  by gameweek [-0.0803, -0.0047]  -> refitting helps
trees_v3          every 4 - frozen   -0.0298  by player [-0.0483, -0.0100]  by gameweek [-0.0541, -0.0087]  -> refitting helps
trees_v3          weekly - every 4   -0.0081  by player [-0.0236, +0.0050]  by gameweek [-0.0284, +0.0101]  -> no real difference
trees_v3_without  weekly - frozen    -0.0331  by player [-0.0553, -0.0102]  by gameweek [-0.0643, -0.0034]  -> refitting helps
trees_v3_without  every 4 - frozen   -0.0199  by player [-0.0374, -0.0029]  by gameweek [-0.0422, +0.0013]  -> can't tell
trees_v3_without  weekly - every 4   -0.0132  by player [-0.0269, +0.0006]  by gameweek [-0.0247, -0.0022]  -> no real difference

-- 3. curve trees_v1: per deadline (weekly better in 10 of 14)
 deadline    n  frozen  weekly    diff
        2 1830  4.6834  4.6834  0.0000
        3 1878  4.8678  4.7931 -0.0747
        4 1962  5.0359  5.0322 -0.0036
        5 1977  4.7743  4.7653 -0.0090
        6 2001  4.5056  4.4810 -0.0246
        7 2001  4.2731  4.2900  0.0169
        8 2004  4.2262  4.1690 -0.0572
        9 2007  4.3374  4.3521  0.0148
       10 2010  4.7277  4.7373  0.0096
       11 2016  4.5616  4.5379 -0.0237
       12 2022  4.3794  4.3785 -0.0009
       13 2025  4.5158  4.5089 -0.0069
       14 1354  4.8269  4.8218 -0.0051
       15  679  5.0102  4.9859 -0.0243
deadlines     n  frozen  weekly  weekly - frozen
    GW2-8 13653  4.6193  4.5977          -0.0216
   GW9-15 12113  4.5688  4.5656          -0.0032

-- 3. curve trees_v3: per deadline (weekly better in 12 of 14)
 deadline    n  frozen  weekly    diff
        2 1830  4.6878  4.6878  0.0000
        3 1878  4.8515  4.8344 -0.0171
        4 1962  4.9848  4.9564 -0.0284
        5 1977  4.6555  4.6126 -0.0429
        6 2001  4.4762  4.3957 -0.0806
        7 2001  4.3253  4.2584 -0.0668
        8 2004  4.1013  4.1038  0.0025
        9 2007  4.2881  4.2599 -0.0282
       10 2010  4.7213  4.6711 -0.0503
       11 2016  4.5455  4.5194 -0.0260
       12 2022  4.4058  4.3130 -0.0929
       13 2025  4.4927  4.4538 -0.0389
       14 1354  4.8740  4.8569 -0.0172
       15  679  4.9576  4.9381 -0.0195
deadlines     n  frozen  weekly  weekly - frozen
    GW2-8 13653  4.5781  4.5442          -0.0339
   GW9-15 12113  4.5597  4.5174          -0.0424

-- 3. curve trees_v3_without: per deadline (weekly better in 13 of 14)  (per-deadline rows left out here; the phase rows follow)
deadlines     n  frozen  weekly  weekly - frozen
    GW2-8 13653  4.6583  4.6195          -0.0388
   GW9-15 12113  4.5887  4.5620          -0.0267

-- 5. QUESTION 2: trees_v3 - trees_v3_without (MSE)
frozen  -0.0561  by player [-0.0828, -0.0275] (width 0.0553)  by gameweek [-0.0846, -0.0265] (width 0.0581)  -> better
weekly  -0.0609  by player [-0.0865, -0.0353] (width 0.0512)  by gameweek [-0.0829, -0.0381] (width 0.0449)  -> better
change (weekly's difference minus frozen's): -0.0048; verdicts agree: True
```


## Our own fixture difficulty, 005a

What it is: two numbers per fixture, 1 (easiest) to 10 (hardest), from the club ratings of task 005
(`docs/contracts.md`, `src/real_fpl/transform/difficulty.py`). Attack difficulty says how little an
average club would be expected to create against this opponent at this venue; defence difficulty
how much it would be expected to concede; steps of 0.125 xG (attack 1 from 2.0 xG up, 10 below 1.0;
defence the mirror image). Forwards and midfielders use the attack number, defenders and goalkeepers
the defence number. The pages and the printed transfer outlook (`ease = (10 - difficulty) / 7`) use
it everywhere FPL's 1-5 was used; FPL's columns stay in `fixtures` but nothing shows them. The
outlook is still only printed: the suggested transfers are unchanged. The points models don't read
it (005 showed the ratings don't improve them). Ratings now also exist at t = 1 (the season's
starting ratings), so GW1 has a difficulty before any match.

How it was checked, by `scripts/check_fixture_difficulty.py` (read-only, reports only, decides
nothing). The numbers below are correlations with the real club xG of a match (the sum of player
xG, as in 005), signs arranged so that higher is better and 0 means no information. Attack: the
correlation of (-difficulty) with xG created; defence: of difficulty with xG conceded. "n" is
always club-sides (two per match). 2026-27 only uses `gameweek <= 15` (the rest is kept unseen for
016a).

```
Club-sides with xG, 2026-27 up to GW15: 2023-24 760, 2024-25 760, 2025-26 760, 2026-27 300

```

### Part 1: fair comparison, 2026-27, FPL as of 2026-09-11, our ratings at t = 4, GW7-11: n = 50 matches, 100 club-sides

| side | FPL | ours 1-10 | ours xG | ours 1-10 minus FPL | 95% interval | ours xG minus FPL | 95% interval |
|---|---|---|---|---|---|---|---|
| attack | +0.06 | +0.28 | +0.27 | +0.22 | [+0.06, +0.37] | +0.21 | [+0.05, +0.35] |
| defence | +0.23 | +0.35 | +0.34 | +0.12 | [-0.04, +0.26] | +0.11 | [-0.03, +0.24] |

### Part 2: all seasons, ours at t = g - L against FPL's latest numbers (FPL has hindsight)

| season | L | n club-sides | attack FPL | attack ours | attack xG | defence FPL | defence ours | defence xG |
|---|---|---|---|---|---|---|---|---|
| 2023-24 | 3 | 682 | +0.26 | +0.30 | +0.32 | +0.40 | +0.37 | +0.39 |
| 2023-24 | 4 | 662 | +0.26 | +0.32 | +0.33 | +0.39 | +0.39 | +0.40 |
| 2023-24 | 5 | 642 | +0.26 | +0.31 | +0.31 | +0.39 | +0.38 | +0.40 |
| 2023-24 | 6 | 620 | +0.25 | +0.31 | +0.31 | +0.39 | +0.38 | +0.39 |
| 2023-24 | 7 | 600 | +0.25 | +0.31 | +0.32 | +0.39 | +0.38 | +0.40 |
| 2024-25 | 3 | 700 | +0.35 | +0.30 | +0.31 | +0.32 | +0.36 | +0.35 |
| 2024-25 | 4 | 680 | +0.34 | +0.30 | +0.30 | +0.33 | +0.35 | +0.36 |
| 2024-25 | 5 | 660 | +0.35 | +0.29 | +0.30 | +0.34 | +0.35 | +0.36 |
| 2024-25 | 6 | 640 | +0.35 | +0.28 | +0.30 | +0.34 | +0.33 | +0.35 |
| 2024-25 | 7 | 620 | +0.35 | +0.28 | +0.29 | +0.34 | +0.33 | +0.34 |
| 2025-26 | 3 | 700 | +0.29 | +0.26 | +0.26 | +0.31 | +0.35 | +0.35 |
| 2025-26 | 4 | 680 | +0.29 | +0.26 | +0.26 | +0.30 | +0.34 | +0.33 |
| 2025-26 | 5 | 660 | +0.29 | +0.26 | +0.27 | +0.31 | +0.34 | +0.34 |
| 2025-26 | 6 | 640 | +0.29 | +0.28 | +0.27 | +0.31 | +0.34 | +0.34 |
| 2025-26 | 7 | 620 | +0.28 | +0.28 | +0.27 | +0.30 | +0.34 | +0.34 |
| 2026-27 | 3 | 240 | +0.28 | +0.22 | +0.22 | +0.26 | +0.28 | +0.28 |
| 2026-27 | 4 | 220 | +0.29 | +0.20 | +0.23 | +0.26 | +0.30 | +0.30 |
| 2026-27 | 5 | 200 | +0.32 | +0.25 | +0.24 | +0.27 | +0.33 | +0.32 |
| 2026-27 | 6 | 180 | +0.29 | +0.22 | +0.22 | +0.31 | +0.37 | +0.37 |
| 2026-27 | 7 | 160 | +0.29 | +0.22 | +0.21 | +0.30 | +0.37 | +0.36 |

### Part 3: before the season starts, GW1-6: ratings at t = 1 only, against t = g (which had seen the matches so far), and FPL's latest (hindsight)

| season | rows | n club-sides | attack FPL | attack t=1 | attack t=1 xG | attack t=g | attack t=g xG | defence FPL | defence t=1 | defence t=1 xG | defence t=g | defence t=g xG |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-26 | all | 120 | +0.30 | +0.25 | +0.25 | +0.24 | +0.25 | +0.33 | +0.31 | +0.30 | +0.34 | +0.32 |
| 2025-26 | a promoted club | 34 | +0.59 | +0.54 | +0.53 | +0.56 | +0.54 | +0.60 | +0.58 | +0.58 | +0.62 | +0.60 |
| 2026-27 | all | 120 | +0.25 | +0.21 | +0.23 | +0.16 | +0.18 | +0.18 | +0.21 | +0.19 | +0.18 | +0.17 |
| 2026-27 | a promoted club | 34 | +0.30 | +0.29 | +0.31 | +0.23 | +0.25 | +0.23 | +0.34 | +0.33 | +0.35 | +0.32 |


**Part 1 is the fair comparison, but not independent evidence.** It uses the same 50 matches
(GW7-11) as the planner's first look at the t = 4 ratings (FPL's numbers as archived on 11 September
2026): the first look's 0.27 / 0.34 for ours and 0.06 / 0.23 for FPL's are the "ours xG" and "FPL"
columns here. What this adds is the 1,000-draw interval (whole matches drawn, both clubs of a match
together) and the rounded 1-10 numbers. It is not a second, independent confirmation. Read: attack
is better with our numbers and the interval is wholly above 0; defence is better too, but its
interval includes 0. Rounding to 1-10 costs nothing visible (+0.28 against +0.27, +0.35 against +0.34).

**Part 2 (FPL has hindsight here):** FPL's numbers are the latest stored ones, revised during the
season, so they know things our ratings of three to seven gameweeks earlier can't. Defence: about
level in 2023-24 (0 to -0.03) and 2024-25 (-0.01 to +0.04), and ours is above FPL's in 2025-26
(+0.03 to +0.04) and 2026-27 (+0.02 to +0.07). Attack:
ours is above FPL's in 2023-24 (+0.04 to +0.06) and below it in 2024-25 (-0.04 to -0.07), 2025-26
(0 to -0.03) and 2026-27 (-0.06 to -0.09), where FPL knew the later gameweeks. So "ours beats FPL"
is a claim about the numbers FPL had on the day (Part 1), not about its final numbers. The lead L
hardly matters (the ratings change slowly), and the rounded number and the unrounded xG agree to
about 0.02.

**Part 3 (before the season starts):** forecasting GW1-6 from the t = 1 ratings alone is about as
good as using the ratings at t = g that had seen the matches so far: 2025-26 attack 0.25 against
0.24, defence 0.31 against 0.34; 2026-27 attack 0.21 against 0.16, defence 0.21 against 0.18. With
120 club-sides per row, differences of a few hundredths are noise. FPL's latest numbers (hindsight)
are about 0.04-0.05 higher in attack in both seasons and level in defence. For matches with a
promoted club ("promoted": either club of the match was not in the previous season's table; n = 34
club-sides per season, few clubs) the correlations are higher in 2025-26 (0.5 to 0.6, a few clubs
with a large spread) and similar in 2026-27; the starting ratings are no worse there. What this
cannot show is how much summer transfers cost: both columns are blind to them.

## Expected xG per match, 005b

Question: does `trees_v3` predict better when told the expected xG of this match, worked out from
plain season averages (variant C of 005: `team_xg_for_pm x opp_xg_against_pm / mu x H` and the
mirror, `mu` and `home` from `team_ratings` at `t = decision_gw`)? The rule, the settings (Poisson,
200 trees, learning rate 0.05, `k` = 5, P of 200 trees), the 100 seeds and the row limit
(2026-27 only with `decision_gw <= 15` and `gameweek <= 15`) were fixed in
`tasks/005b-match-xg-plain.md` before any 2026-27 result. Nothing was saved as a new version; no
table, prediction or `train` output changes. The script and tests are in commit `9bc3bec`, made
after run 1 and before run 2: `scripts/experiment_match_xg.py`, `tests/test_experiment_match_xg.py`.

**Verdict by the rule: can't tell.** C minus base on 2026-27 is -0.0096, by player [-0.0307,
+0.0109] and by match [-0.0337, +0.0139]: both intervals contain 0, so "pass" fails (and "drop"
needs both above 0). C also beats only 55 of the 100 random variants (needs 95 to pass). Don't ship.
What follows (spec): look again after the season, judged only on rows not scored here
(`decision_gw` and `gameweek` from 16 on), after agreeing with 016a how GW16 on is shared; GW2-15
is shown beside it. The script and its tests stay for that.

### Run 1: 2025-26, fitted on 2024-25 (checks the script, not judged)

Base MSE 3.8479 and C 3.8259, as expected (n = 84,196). C - base -0.0220, by player [-0.0379,
-0.0069], by match [-0.0398, -0.0040]. `decision_gw <= 12`: +0.0072 (n = 24,189); after 12: -0.0338
(n = 60,007), the same as 005's table. The 100 random variants minus base: lowest -0.0142, 5th
-0.0113, median +0.0071, 95th +0.0269, highest +0.0339; C beats all 100 (loses to 0).

### Run 2: 2026-27, fitted on 2024-25 + 2025-26, once (n = 25,766)

Base was checked first: n = 25,766, MSE 4.5694 (limit: within 0.001 of 4.5695), so C and the random
variants were fitted after it. "Regulars" are `minutes_l4 >= 60`.

```
group                      model  n      mse     rmse    poisson_dev  bias
all                        base   25766  4.5694  2.1376  1.8392  -0.0135
all                        C      25766  4.5598  2.1354  1.8359  -0.0049
GKP                        base    2850  2.6293  1.6215  0.9430  -0.0972
GKP                        C       2850  2.6050  1.6140  0.9465  -0.0738
DEF                        base    8404  5.0155  2.2395  2.1465  -0.0077
DEF                        C       8404  4.9970  2.2354  2.1381  +0.0128
MID                        base   11473  4.4856  2.1179  1.8097  +0.0061
MID                        C      11473  4.4762  2.1157  1.8066  +0.0051
FWD                        base    3039  5.4715  2.3391  1.9412  -0.0253
FWD                        C       3039  5.4995  2.3451  1.9448  -0.0273
regulars                   base    7030 10.1559  3.1868  2.9346  -0.1137
regulars                   C       7030 10.1449  3.1851  2.9323  -0.0851
h=0                        base    9267  4.3327  2.0815  1.6586  -0.0155
h=0                        C       9267  4.3233  2.0793  1.6583  -0.0067
h=1                        base    8588  4.5961  2.1439  1.8645  -0.0151
h=1                        C       8588  4.5792  2.1399  1.8592  -0.0083
h=2                        base    7911  4.8177  2.1949  2.0233  -0.0095
h=2                        C       7911  4.8156  2.1945  2.0186  +0.0008
decision_gw <= 12          base   21708  4.5454  2.1320  1.8573  -0.0148
decision_gw <= 12          C      21708  4.5327  2.1290  1.8524  -0.0054
decision_gw > 12           base    4058  4.6977  2.1674  1.7424  -0.0068
decision_gw > 12           C       4058  4.7044  2.1690  1.7477  -0.0025
```

C minus base (MSE), 1000 bootstrap draws, seed 0:

| Rows | n | Difference | By player | By match |
|---|---|---|---|---|
| all | 25,766 | -0.0096 | [-0.0307, +0.0109] | [-0.0337, +0.0139] |
| `decision_gw <= 12` | 21,708 | -0.0127 | [-0.0360, +0.0093] | [-0.0394, +0.0124] |
| `decision_gw > 12` | 4,058 | +0.0066 | [-0.0448, +0.0548] | [-0.0543, +0.0667] |

The 100 random variants minus base (MSE): lowest -0.0476, 5th percentile -0.0317, median -0.0078,
95th percentile +0.0169, highest +0.0289. C's -0.0096 is near the middle: C beats 55 and loses to 45.
On this season, a pair of random columns lowers MSE about as often as it raises it, and its median
is about as good as C. So C's -0.0096 is not distinguishable from what useless extra columns do to a
refit.

Beside the rule, not judged:

- **Walk-forward** (base and C refitted at every deadline GW2-15, rows of `walk_forward.training_rows`;
  n = 25,766, every row has `decision_gw >= 2`): base 4.5414, C 4.5508, C - base **+0.0094**, by player
  [-0.0122, +0.0287], by match [-0.0208, +0.0396]; `decision_gw <= 12` +0.0113, after 12 -0.0009. The
  sign is the **opposite** of the frozen comparison (-0.0096); both intervals contain 0.
- **`two_part_v3`, frozen**, with and without C's columns: base 4.5615, C 4.5630, C - base +0.0015,
  by player [-0.0221, +0.0265], by match [-0.0298, +0.0312]; `decision_gw <= 12` -0.0048, after 12
  +0.0352. Also no gain (opposite sign to `trees_v3`'s -0.0096, no real difference).

Neither changes the verdict. Summary: 2025-26's -0.0220 did not repeat on 2026-27 in a form we can
tell from noise: the gain is a third of the size, the walk-forward and the two-part model do not show
it, and C sits mid-pack among random columns. With 25,766 rows (against 84,196) the intervals are
about twice as wide, so this is also not evidence that C does nothing.

### Checks

- `uv run pytest -q`: 403 passed (25 new in `tests/test_experiment_match_xg.py`): both columns worked
  by hand for a home and an away row, the two clubs mirror; columns at deadline t unchanged when
  `team_ratings` rows of other t change; random columns the same for the same seed whatever the row
  order, the same pair for every player of a club in a match, mirrored, different seeds differ (mean
  1.4, sd 1.4 / sqrt(8)); the rule's every line, including "good intervals but 94 beaten" and "bad
  intervals but worse than only 94" as "can't tell"; run 2 stops after base when base is off, and
  fits C and the random variants when it is not; the row guards (scored season, 2022-23, 2023-24, 2026-27
  above GW15).
- Run 1 gave 3.8479 and 3.8259 before 2026-27 was loaded. Run 2's base: n = 25,766, 4.5694.
- The script asserts that no row of 2024-25 to 2026-27 lacks a rating or an average, that fits use
  exactly the earlier seasons and none of 2022-23 or 2023-24, and that no 2026-27 row above GW15 is
  fitted or scored; `walk_forward.check_fit_rows` runs on every walk-forward fit.
- Both runs ran once each; no bug was found after the 2026-27 result, so nothing was rerun or changed.
  Run time: run 1 78 s, run 2 176 s (7 processes x 2 threads, 100 random variants, 28 walk-forward
  fits, 2 two-part fits).

## Return dates in the news, 009

Decided 2026-12-29. When FPL's news gives a date ("Suspended until 2 Jan", "Hamstring injury -
Expected back 16 Jan") the injury flag now applies to **every** match of his that kicks off before
that date, at any horizon, not only the next one. There the factor is chance/100 as before, and 0
when FPL gives no chance number (a dated flag means out). Everything else is as before: horizon 0
always uses the flag, status `u` all horizons, undated flags (unknown return, N% chance) unchanged,
and rows **after** the date are not raised. Why no raising: before the date the player really was
out (injuries 52 of 55, suspensions 27 of 27 on 2026-27); after an "Expected back" date only 11 of
69 played their club's next match, so the date is a lower bound. The date is read by
`transform/news.py` (`out_until`): the year is the one that puts the date nearest to the snapshot's
time, allowing 60 days before it, so it is point-in-time. The fixture's kickoff is
`model_rows.kickoff_utc`, which is today's value and not the one known at the deadline: a match
moved after the snapshot can enter or leave a date's cover in the 2026-27 scores.

The app also marks players one yellow card from a ban (`yellow_risk`: 4/9/14 yellows with the
club's league matches played under 19/32/38) and shows "out until 16 Jan - misses GW19-20". Both
are display only; the yellow cards are not in the predictions.

### The size of the effect (throwaway check, laptop database, nothing written)

Same fitted models (the shown version, `two_part_v3_avail`), scored with the old rule (horizon 0
only) and the new one. No verdict is attached.

**Live deadline (GW18):** 9 of 691 players change their 3-gameweek total, sum of changes -10.7
points. Old total, new total, change:

| player | old | new | change |
|---|---|---|---|
| Bobb | 2.20 | 0.00 | -2.20 |
| Talbi | 2.14 | 0.00 | -2.14 |
| Goretzka | 1.98 | 0.00 | -1.98 |
| King | 1.90 | 0.00 | -1.90 |
| Wood | 1.66 | 0.81 | -0.85 |
| Baleba | 0.77 | 0.00 | -0.77 |
| Tosin | 1.08 | 0.60 | -0.47 |
| Ahanor | 0.72 | 0.38 | -0.35 |
| Endo | 0.05 | 0.00 | -0.05 |

**2026-27 deadlines with snapshots (test season, 29,853 rows, 6,896 with a snapshot flag, 410 with a
date):** the rule changes the prediction on **n = 88** rows. On those rows the mean squared error is
**1.952 old, 0.034 new**; the mean prediction falls from 1.09 to 0.00 against a mean actual of 0.034.
By deadline (n, old, new): GW4 15, 0.385, 0.000; GW12 18, 1.914, 0.000; GW13 15, 2.522, 0.000; GW14
10, 2.234, 0.000; GW15 14, 3.057, 0.071; GW16 16, 1.786, 0.125. Over all test rows the mean squared
error moves from 4.5329 to 4.5272. Only 88 rows and mostly one-off injuries, so the size is small;
the check says what changed, not that the rule is right beyond these rows.
