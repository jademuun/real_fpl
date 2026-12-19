# 017: Walk-forward evaluation (an experiment)

Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-19)   ·   Runs beside: 005

## Goal
Score the models the way they are used: to predict from a deadline, fit on everything known before
it, then step to the next deadline. Answer two questions:
1. **Does refitting during the season help**, and how often is enough? Today's test score comes from
   a model frozen at the start of the season, but the live model is refitted on every `train`.
2. **Would walk-forward judge an experiment the same way** as the current split? Checked on one we
   already know: 003b's `minutes_last`.

Nothing ships from this task: no prediction, table or `train` output changes.

## Context
- **What a refit changes.** The features already follow this season (form, team strength, the DC hit
  rates) at every deadline. A refit only updates the rule from features to points.
- **What we expect, written before any result:** little gain for v3, because its DC part is a
  formula and the rule from features to points should change slowly. One gameweek adds about 3% more
  rows on 2025-26 (one earlier season) and about 1% on 2026-27 (two). On 2025-26 that adds up: the
  last fit has more than twice the rows of the first, so any gain should grow through the season. A
  larger gain for `trees_v1` on 2025-26: DC points began that season, 2024-25 has none, and v1 can
  only learn them from rows of the new season.
- **Settings stay fixed** (loss, size, `k`, size of P): the ones `train` chooses on 2025-26, for every
  schedule. So 2025-26's scores are slightly optimistic, and **they lean towards frozen**: the
  settings were picked as the best for a model fitted on 2024-25 only and scored on these same rows.
  A gain from refitting there is therefore believable; a tie is weaker evidence. 2026-27 has neither
  problem, so it decides.
- **GW16 on stays unseen.** 016a needs 2026-27 from GW16 for its own test. Use only rows with
  `decision_gw <= 15` and `gameweek <= 15` of 2026-27, for fitting and for scoring, fixed in the
  script, also if it's run again later.
- **Not the `_avail` versions.** They need FPL's flag, and the snapshots have a gap (GW4-10).

## The three schedules
For a season, each deadline t (GW2 to the last) is predicted by the newest model fitted at or before t:

| Schedule | Fitted at |
|---|---|
| frozen | GW2 only |
| every 4 | GW2, 6, 10, ... |
| weekly | every deadline |

- **A fit at t uses:** all rows of the earlier seasons in `SPLIT`, plus this season's rows with
  **`gameweek < t`**. `gameweek` is when the match is played. Filtering on `decision_gw < t` instead
  would be a leak: a row seen from GW t-1 can be about a match in GW t+1.
- Earlier seasons are 2024-25 for 2025-26, and 2024-25 + 2025-26 for 2026-27. Never 2022-23 or
  2023-24 (`train.load`'s default already leaves them out).
- **At GW2 there are no rows of this season yet** (the first target is GW2), so frozen is exactly the
  model `train` scores today.
- **Predict at t:** rows with `decision_gw == t`, horizons 0, 1 and 2.
- A fit at t is the same for every schedule, so fit weekly once and pick the predictions for the
  other two from those models: 37 fits of each model for 2025-26, 14 for 2026-27.

## The models
Built from `train.py`'s own functions, with `chosen`, `chosen_v3` and `p_iter`s as below:
- `trees_v1`: `fit`, with v1's settings.
- `trees_v3`: `fit_ex_dc` + P + the DC formula, with `minutes_last` in both fitted parts.
- `trees_v3_without`: the same, without `minutes_last` (that is v2), **with v3's settings and P
  size**, so that the column is the only difference.

The two-part models are left out: they'd double the fits and wouldn't change either answer.

Choose the settings by the same code as `train`: run `train.run(conn, write=False)` once. It returns
`chosen` and `chosen_v3`, and v3's P size is in `p_v3["validation"]["p_iter"]`. Its reports also give
the numbers for the frozen check below. `run` scores every known 2026-27 row, so once results from
GW16 on are loaded, never print or save its test report.

## The report
Per season and model, over the rows above:
1. **Each schedule's** n, RMSE, MSE, Poisson deviance and bias: all rows, per position, regulars
   (`minutes_l4 >= 60`), and per horizon.
2. **Question 1:** MSE of weekly minus frozen, every 4 minus frozen, and weekly minus every 4, with
   **two** 95% intervals from `bootstrap_mse_diff`: by player, and by the match's `(season,
   gameweek)`. The function takes any label as its first argument, so it needs no change.
3. **The curve:** per deadline, n, the MSE of frozen and weekly and their difference, plus the number
   of deadlines where weekly is better. Also the difference for GW2-13, 14-26 and 27-38 (2026-27:
   GW2-8 and 9-15). It shows whether a gain grows as rows come in.
4. **DC:** `trees_v1`'s bias for DEF on 2025-26, frozen and weekly, in the same three parts.
5. **Question 2:** MSE of `trees_v3` minus `trees_v3_without` with both intervals, under frozen
   and under weekly, and the widths. Also the change between the two (weekly's difference minus
   frozen's), without an interval.

Why two intervals: a refit can move a whole position or gameweek together, and resampling players
treats those errors as independent, so that interval alone is too narrow. In 005 the choice of label
changed a result. 2026-27 has only 14 gameweeks to resample, so its interval is rough: say so.

## How to read it (fixed before any result)
For question 1, per model and season, on all rows. **Both intervals must meet the condition.** Take
the first line that fits:

| Verdict | Weekly minus frozen |
|---|---|
| no real difference | both intervals lie within ±0.03 (also if they exclude 0) |
| refitting helps | both lie wholly below 0 |
| refitting hurts | both lie wholly above 0 |
| can't tell | anything else |

±0.03 is about half of what `minutes_last` gave (-0.06), the smallest gain we have thought worth
keeping. "Every 4 is enough" if weekly minus every 4 comes out as "no real difference".

**What follows: `trees_v1` on 2026-27 decides**, because v1 is what the app shows. v3 and 2025-26 are
reported next to it; if they disagree, say so. Erik takes the final decision.

| Verdict | Proposal |
|---|---|
| refitting helps | walk-forward becomes the test score in `train` (its own task) |
| no real difference | the current test is a fair estimate of live and stays |
| can't tell | the current test stays; look again after the season, once 016a has used GW16 on |
| refitting hurts | the current test stays, and we discuss whether live should refit during the season |

For question 2, per season: each schedule says "better" (both intervals below 0), "worse" (both
above 0) or "unclear" (anything else). The verdicts agree if the two words are the same.
`minutes_last` was a clear gain, so agreement shows only that walk-forward sees a clear effect, not
that it judges close calls the same way. The write-up must say so.

## Files to touch
- `src/real_fpl/model/walk_forward.py` (new): which rows a fit at t may use, which fit serves which
  deadline, and the loop. Pure functions on data frames, so that they can be tested without a database
- `scripts/walk_forward.py` (new): read-only (`db.connect(readonly=True)`); runs it, prints the report
- `tests/test_walk_forward.py` (new)
- `docs/modelling.md`: new section "Walk-forward, 017" at the end
- `.gitignore`: add `data/walk_forward/` (`data/` isn't ignored as a whole)

**Not `train.py`** (nothing in it needs to change) **or `evaluate.py`** (005, in progress, changes the
bootstrap there). `docs/modelling.md` is shared with 005: if 005 merges first, add this section after
its own.

## Running it
- Save every prediction to `data/walk_forward/`, one file per season and deadline, with
  the settings used. The report can be printed again without refitting. A rerun reuses a file only if a
  hash matches, made from the settings, the feature columns, the training and predicted rows (keys
  and values) and the source of `walk_forward.py` and `train.py`. `--force` refits everything.
- Fit deadlines in parallel processes, with the threads per process limited (`OMP_NUM_THREADS`) so
  that processes x threads stays at or below the number of cores. Check first that nothing else heavy
  is running: 005's scripts use the same laptop.
- One fit of 100 trees on 2024-25 took 1.9 s on 4 threads. Time one deadline and print the expected
  total before starting the rest.

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Leakage test: change `points`, `points_ex_dc` and `actual_minutes` of every row with
      `gameweek >= t`; the rows a fit at t uses, and its predictions at t, stay identical
- [ ] Show that this test fails with `decision_gw < t` as the filter, then undo that
- [ ] Hand-made tests: the fit at GW2 has no rows of its own season; every 4 uses the GW6 fit for
      GW6-9; a double gameweek; a horizon-2 row enters only after its match's gameweek
- [ ] The script asserts, for every fit: no row of a later season, none from 2022-23 or 2023-24, none
      of 2026-27 above GW15; and every training row kicked off before the first match of GW t
- [ ] **Frozen equals `train`:** `trees_v1` and `trees_v3` have the same n, RMSE, Poisson deviance and
      bias as `train`'s validation report (n = 84,196) and test report (n = 25,766): n exactly, the rest
      to 4 decimals. If results from
      GW16 on have been loaded by then, `train`'s test report covers more rows: compare only the
      validation report, and say so
- [ ] Weekly, every 4 and frozen use the same fit at GW2
- [ ] `docs/modelling.md` has the tables, the verdict on each question by the rules above, and whether
      our expectations held
- [ ] `git diff master --stat` shows only the files above and this spec

## Out of scope
- Changing `train`'s test score, the live predictions or the app
- Choosing settings again at each step, sliding windows, season weights
- Training on 2022-23 or 2023-24
- Judging 005 with it (a good next use, once this works)
