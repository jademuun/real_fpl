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
the seasons in `SPLIT` unless asked, so no model trains on them. Whether to use 2023-24 is task 016's question.

**Never train on 2022-23 as it is stored.** For GW1-15 the source has 0 where starts, xG and xGC are
really unknown (they only appear from GW16), so `start_rate`, `xg90` and the team xG features are
wrong all season. Its minutes, points and cup matches are fine.
