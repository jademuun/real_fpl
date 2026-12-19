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


## Schedule-adjusted ratings, 005

Question: do the v3 models get better if they are told how strong each club's attack and defence is
after allowing for the opponents it has faced, with last season's ratings as the starting point?
Built as an experiment with the keep-rule fixed in `tasks/005-schedule-adjusted-strength.md` before
any 2025-26 result. **Result: no. B (the only variant that could ship) fails lines 1 and 2 of the
rule. The test season (2026-27) was not loaded.** `transform/ratings.py`, the `team_ratings` table
and their tests stay whatever the result. The spec says to remove the three experiment tuples'
columns, their tests and the script when the rule isn't met; nothing has been removed yet, the
planner decides.

### What was built

- `src/real_fpl/transform/ratings.py` (pure): expected xG of a side = `mu x att x def x (H or 1/H)`,
  fitted at every deadline t on that season's settled league matches with `gameweek < t`, a Poisson
  fit with a prior by fixed-point iteration, normalised so both ratings have geometric mean 1. The
  prior is last season's final rating pulled toward 1 by `RHO`, with weight `K` matches; promoted
  clubs get the mean of the relegated clubs' final ratings. `mu` and `H` also carry over (weight
  100 sides). 2023-24 starts cold (2022-23 is never used).
- `team_ratings (season, t, team, pl_team_id, att, def, mu, home, n_matches)`, written by
  `build-features` in the same transaction as `model_rows` (contract in `docs/contracts.md`).
- Experiment columns in `model_rows`: A `FEATURES_RATINGS`, B `FEATURES_MATCH_XG`, C
  `FEATURES_MATCH_XG_PLAIN`; in none of `FEATURES`, `FEATURES_EX_DC`, `FEATURES_LAST`.
- `bootstrap_mse_diff`'s first argument is now `clusters` (players as before; matches for 005).
- `scripts/experiment_ratings.py` (`--grid` for k and rho; the validation run; `--test`).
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

**C beats B**, and not by chance: B - C on `trees_v3` is +0.0263, by player [+0.0108, +0.0426], by
match [+0.0067, +0.0470]. So the follow-up idea is "plain xG matchups" (C): the same two columns
from plain season-to-date averages, no ratings. The schedule adjustment and the carry-over do not
help over plain averages here. (C was not the rule's variant: it can't ship in this task, and
choosing it after seeing it win on validation would need its own test-season check.)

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

- `uv run pytest`: 318 passed. `test_no_feature_sees_the_future` covers all eight new columns and
  asserts that none is all NULL on the rows it compares.
- That test fails when the ratings are fitted on `gameweek <= t` (for t = 2, 3, 4; at t = 5 the
  sample has no played match from gameweek 5 on to rewrite); undone.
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

### Every table (script output, verbatim)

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

=== A: extra columns ('minutes_last', 'team_att', 'team_def', 'opp_att', 'opp_def') ===
                     group       model     n   rmse    mse  poisson_dev    bias
                       all    trees_v3 84196 1.9678 3.8724       1.5716  0.0129
                       all two_part_v3 84196 1.9665 3.8670       1.5621  0.0486
regulars (60+ min, last 4)    trees_v3 19295 3.1261 9.7725       2.8766  0.0229
regulars (60+ min, last 4) two_part_v3 19295 3.1253 9.7676       2.8696  0.0971
                       GKP    trees_v3  9699 1.4260 2.0335       0.9687 -0.0381
                       GKP two_part_v3  9699 1.4097 1.9874       0.9351  0.0033
                       DEF    trees_v3 27579 2.1385 4.5732       1.9159 -0.0381
                       DEF two_part_v3 27579 2.1358 4.5615       1.9051  0.0045
                       MID    trees_v3 37650 1.9205 3.6884       1.4711  0.0530
                       MID two_part_v3 37650 1.9252 3.7064       1.4704  0.0844
                       FWD    trees_v3  9268 2.1115 4.4586       1.5861  0.0548
                       FWD two_part_v3  9268 2.1024 4.4200       1.5698  0.0814
                       h=0    trees_v3 28905 1.9242 3.7026       1.4446 -0.0004
                       h=0 two_part_v3 28905 1.9288 3.7201       1.4479  0.0523
                       h=1    trees_v3 28065 1.9759 3.9042       1.5978  0.0149
                       h=1 two_part_v3 28065 1.9731 3.8932       1.5845  0.0461
                       h=2    trees_v3 27226 2.0050 4.0198       1.6794  0.0248
                       h=2 two_part_v3 27226 1.9990 3.9960       1.6602  0.0472
         decision_gw <= 12    trees_v3 24189 2.0429 4.1736       1.6368 -0.0064
         decision_gw <= 12 two_part_v3 24189 2.0444 4.1795       1.6310  0.0316
          decision_gw > 12    trees_v3 60007 1.9367 3.7509       1.5453  0.0206
          decision_gw > 12 two_part_v3 60007 1.9342 3.7411       1.5343  0.0554
chosen trees_v3: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
chosen two_part_v3: {'loss': 'squared_error', 'max_iter': 200, 'learning_rate': 0.05}, k=5
P(plays): 200 iterations
          rows     n  log_loss    auc
      all rows 84196    0.3185 0.9324
minutes_l4 > 0 41683    0.4824 0.7800

A - base, MSE difference with 95% intervals by player and by match (1000 draws, seed 0):
                     group       model     n  players  matches  mse_diff  player_lo  player_hi  match_lo  match_hi
                       all    trees_v3 84196      840      370    0.0245     0.0026     0.0450   -0.0073    0.0593
                       all two_part_v3 84196      840      370    0.0279     0.0078     0.0508   -0.0041    0.0599
regulars (60+ min, last 4)    trees_v3 19295      400      370    0.0625    -0.0211     0.1410   -0.0710    0.1901
regulars (60+ min, last 4) two_part_v3 19295      400      370    0.0688    -0.0067     0.1442   -0.0514    0.1915
                       GKP    trees_v3  9699       97      370    0.0342    -0.0094     0.0883   -0.0151    0.0839
                       GKP two_part_v3  9699       97      370   -0.0245    -0.0727     0.0280   -0.0706    0.0243
                       DEF    trees_v3 27579      270      370    0.0042    -0.0292     0.0346   -0.0431    0.0472
                       DEF two_part_v3 27579      270      370    0.0111    -0.0281     0.0461   -0.0407    0.0646
                       MID    trees_v3 37650      379      370    0.0298    -0.0031     0.0637   -0.0047    0.0664
                       MID two_part_v3 37650      379      370    0.0479     0.0174     0.0779    0.0151    0.0823
                       FWD    trees_v3  9268       94      370    0.0527    -0.0243     0.1384   -0.0418    0.1396
                       FWD two_part_v3  9268       94      370    0.0512    -0.0250     0.1334   -0.0502    0.1396
                       h=0    trees_v3 28905      840      370    0.0158    -0.0059     0.0386   -0.0190    0.0508
                       h=0 two_part_v3 28905      840      370    0.0344     0.0127     0.0595   -0.0012    0.0713
                       h=1    trees_v3 28065      838      360    0.0207    -0.0038     0.0455   -0.0151    0.0551
                       h=1 two_part_v3 28065      838      360    0.0208    -0.0041     0.0463   -0.0158    0.0532
                       h=2    trees_v3 27226      832      350    0.0375     0.0096     0.0652    0.0015    0.0724
                       h=2 two_part_v3 27226      832      350    0.0282     0.0017     0.0542   -0.0080    0.0624
         decision_gw <= 12    trees_v3 24189      752      130    0.0521     0.0016     0.1022   -0.0253    0.1288
         decision_gw <= 12 two_part_v3 24189      752      130    0.0326    -0.0167     0.0810   -0.0388    0.1015
          decision_gw > 12    trees_v3 60007      840      260    0.0133    -0.0065     0.0337   -0.0202    0.0426
          decision_gw > 12 two_part_v3 60007      840      260    0.0259    -0.0006     0.0527   -0.0087    0.0574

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

=== C: extra columns ('minutes_last', 'match_xg_for_plain', 'match_xg_against_plain') ===
                     group       model     n   rmse    mse  poisson_dev    bias
                       all    trees_v3 84196 1.9560 3.8259       1.5539  0.0022
                       all two_part_v3 84196 1.9585 3.8357       1.5568  0.0147
regulars (60+ min, last 4)    trees_v3 19295 3.1046 9.6383       2.8374  0.0073
regulars (60+ min, last 4) two_part_v3 19295 3.1093 9.6677       2.8472  0.0048
                       GKP    trees_v3  9699 1.4152 2.0027       0.9613 -0.0415
                       GKP two_part_v3  9699 1.4150 2.0022       0.9437 -0.0054
                       DEF    trees_v3 27579 2.1274 4.5260       1.8916 -0.0491
                       DEF two_part_v3 27579 2.1299 4.5365       1.8997 -0.0407
                       MID    trees_v3 37650 1.9099 3.6478       1.4566  0.0425
                       MID two_part_v3 37650 1.9110 3.6519       1.4583  0.0552
                       FWD    trees_v3  9268 2.0915 4.3742       1.5643  0.0371
                       FWD two_part_v3  9268 2.1014 4.4160       1.5781  0.0362
                       h=0    trees_v3 28905 1.9148 3.6665       1.4324 -0.0100
                       h=0 two_part_v3 28905 1.9175 3.6767       1.4370  0.0138
                       h=1    trees_v3 28065 1.9644 3.8590       1.5772  0.0034
                       h=1 two_part_v3 28065 1.9667 3.8681       1.5813  0.0140
                       h=2    trees_v3 27226 1.9902 3.9611       1.6587  0.0140
                       h=2 two_part_v3 27226 1.9928 3.9712       1.6586  0.0164
         decision_gw <= 12    trees_v3 24189 2.0319 4.1287       1.6204 -0.0099
         decision_gw <= 12 two_part_v3 24189 2.0346 4.1395       1.6253  0.0033
          decision_gw > 12    trees_v3 60007 1.9245 3.7039       1.5270  0.0071
          decision_gw > 12 two_part_v3 60007 1.9270 3.7133       1.5291  0.0193
chosen trees_v3: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
chosen two_part_v3: {'loss': 'poisson', 'max_iter': 200, 'learning_rate': 0.05}, k=5
P(plays): 200 iterations
          rows     n  log_loss    auc
      all rows 84196    0.3192 0.9320
minutes_l4 > 0 41683    0.4834 0.7792

C - base, MSE difference with 95% intervals by player and by match (1000 draws, seed 0):
                     group       model     n  players  matches  mse_diff  player_lo  player_hi  match_lo  match_hi
                       all    trees_v3 84196      840      370   -0.0220    -0.0379    -0.0069   -0.0398   -0.0040
                       all two_part_v3 84196      840      370   -0.0034    -0.0171     0.0113   -0.0206    0.0137
regulars (60+ min, last 4)    trees_v3 19295      400      370   -0.0716    -0.1331    -0.0219   -0.1411   -0.0015
regulars (60+ min, last 4) two_part_v3 19295      400      370   -0.0311    -0.0833     0.0202   -0.0956    0.0360
                       GKP    trees_v3  9699       97      370    0.0034    -0.0273     0.0358   -0.0258    0.0348
                       GKP two_part_v3  9699       97      370   -0.0096    -0.0387     0.0183   -0.0400    0.0197
                       DEF    trees_v3 27579      270      370   -0.0430    -0.0725    -0.0167   -0.0711   -0.0114
                       DEF two_part_v3 27579      270      370   -0.0140    -0.0380     0.0102   -0.0408    0.0147
                       MID    trees_v3 37650      379      370   -0.0107    -0.0353     0.0131   -0.0324    0.0127
                       MID two_part_v3 37650      379      370   -0.0066    -0.0253     0.0126   -0.0247    0.0137
                       FWD    trees_v3  9268       94      370   -0.0316    -0.0865     0.0243   -0.0883    0.0291
                       FWD two_part_v3  9268       94      370    0.0472    -0.0044     0.0994   -0.0033    0.1028
                       h=0    trees_v3 28905      840      370   -0.0204    -0.0373    -0.0036   -0.0431    0.0008
                       h=0 two_part_v3 28905      840      370   -0.0090    -0.0248     0.0071   -0.0328    0.0126
                       h=1    trees_v3 28065      838      360   -0.0244    -0.0408    -0.0072   -0.0448   -0.0024
                       h=1 two_part_v3 28065      838      360   -0.0044    -0.0201     0.0115   -0.0261    0.0167
                       h=2    trees_v3 27226      832      350   -0.0213    -0.0414    -0.0027   -0.0408   -0.0004
                       h=2 two_part_v3 27226      832      350    0.0034    -0.0132     0.0201   -0.0183    0.0257
         decision_gw <= 12    trees_v3 24189      752      130    0.0072    -0.0224     0.0367   -0.0269    0.0386
         decision_gw <= 12 two_part_v3 24189      752      130   -0.0074    -0.0350     0.0216   -0.0408    0.0216
          decision_gw > 12    trees_v3 60007      840      260   -0.0338    -0.0512    -0.0159   -0.0557   -0.0133
          decision_gw > 12 two_part_v3 60007      840      260   -0.0018    -0.0185     0.0155   -0.0217    0.0175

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
