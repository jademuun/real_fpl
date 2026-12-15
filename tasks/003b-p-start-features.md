# 003b: Better P(plays) from who starts (an experiment)

Status: paused (after 014)   ·   Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-15)

> **Paused 2026-12-15 (Erik):** European and cup matches come first, as task 014. Before starting,
> revise this spec: `days_rest` must count those matches, and consider features such as "played
> midweek" or "European match within 4 days". The keep-or-drop rule stays.
>
> **Age is back in (Erik, 2026-12-15):** 014 fills in the missing birth dates. Add age at kickoff as
> a feature. The trees can combine it with midweek minutes by themselves ("35 and played 90 on
> Wednesday"). For the few still unknown, use the median age of the position, not "missing", which
> would hint at who later left. Check first that it's only a few. Note that P means "any minutes":
> an older player taken off after 60 still counts as playing (that's the three-part model's job).

> **Also to revise (2026-12-16), after 016:** 004 has taken the names `two_part_v2` and
> `two_part_v2_avail`, so step 2 needs new ones; 016 adds the player bootstrap this spec asks for;
> and the training seasons follow 016's result.

## Goal
Help P(plays) tell *which* players in contention will miss a match, using past starts, the club's
rotation and days of rest. **It's an experiment: the rule for keeping it is fixed below, before
any result is seen. If the rule isn't met, nothing ships.**

## Context
- 003a (`docs/modelling.md`, "P(plays) calibration, 003a"): P's level is fine, its separation is
  weak (AUC among regulars 0.59 validation, 0.65 test), and it is almost entirely `minutes_l4`.
  90/90/90/43 (started all 4) and 90/90/90/42 (came on as a sub once) look the same to it.
- P drives `two_part_v1`, `two_part_v1_avail` and 012c's bench cover. The UI's main prediction
  (`trees_v1_avail`) doesn't use P.
- Checked on the laptop DB 2026-12-15: `starts` has no NULLs and every settled match has exactly
  11 starters per side, in all three seasons. After two starts in a row, a player misses the next
  match about 8-9% of the time; roughly a third of those start again straight after.

## The features (decided)
All measured up to and including the as-of match, settled matches only (006), except
`days_rest`, which is about the schedule. New columns in `model_rows`, DOUBLE PRECISION.

| Group | Column | Meaning |
|---|---|---|
| A | `starts_l4` | share of his last 4 listed matches he started |
| A | `start_streak` | consecutive starts ending at the as-of match (0 if he didn't start it) |
| A | `minutes_last` | his minutes in the as-of match |
| A | `single_miss_rate` | times he started, then had 0 minutes, then started again, ÷ his starts so far (0 if no starts). Counted only once the third match is played, so it never looks ahead. Can't tell a rest from a knock |
| B | `club_changes_l4` | mean number of changes to the club's starting XI from its previous settled match (0-11), over its last 4 settled matches that have a previous one; NULL if none. The club is his club as of the deadline (`target_rows.team`) |
| B | `days_rest` | days between the club's previous **scheduled** league match and this one, from `fixtures.kickoff_utc`. The schedule is known in advance, so for horizons 1-2 the previous match may itself be unplayed |

They go in a new tuple `P_EXTRA` in `model_rows.py`, **not** in `FEATURES`: only the P classifier
may read them (`FEATURES + P_EXTRA`), so S and the trees stay exactly as they are and any effect
comes from P alone.

**Left out on purpose:**
- **Age** (*outdated, see the note at the top: 014 fixes this*). `players.birth_date` is missing for everyone who has left the league (about a third of
  2024-25 appearances), so "age is missing" means "he later left": a leak of the future.
- **Injury history:** snapshots only began in September 2026. **Cup and European matches:** no
  source, so `days_rest` misses them; say so in the write-up.

## Step 1: the experiment
`scripts/experiment_p.py` (read-only, reuses `train.py`'s functions), fitted on 2024-25, scored
on validation (2025-26). Three variants: **base** (`FEATURES`), **A**, **A+B**. Each picks its
size from `P_ITERS` by validation log loss, as today.

- **In contention** = `minutes_l4 > 0` (41,683 validation rows). This is the main group: it
  includes players losing their place, whom "regulars" mostly leaves out.
- For each variant, for contention / regulars / strict regulars / all: n, log loss, AUC, mean P vs
  actual; and for `P × S` (S unchanged): MSE and Poisson deviance.
- Difference from base in log loss with a **95% bootstrap interval that resamples players**, not
  rows (1,000 draws, fixed seed): one player's rows are correlated, and resampling rows would make
  the interval look far too narrow. Use the same draws for every variant.
- Permutation importance of the winner, and P before/after for Vuskovic p610799, Calafiori p466075,
  Haaland p223094 at the live gameweek.

**The rule.** A variant passes if, on validation:
1. contention log loss is lower than base, with the whole 95% interval below 0; and
2. regulars' log loss is not higher than base; and
3. the MSE of `P × S` over all rows is not higher than base (to 3 decimals).

If both pass, choose A unless A+B beats A by rule 1 as well (fewer features win ties). Only then
score the chosen variant and base **once** on the test season, as an honest estimate and not as
another vote: report it either way, and say so plainly if it disagrees.

**Then stop and report to the planner**, with the tables. Erik decides on step 2.

## Step 2: ship it (only if the rule is met and Erik says go)
- `fit_played` uses the chosen columns. New versions `two_part_v2` and `two_part_v2_avail` replace
  the v1 pair in what `train` writes: v1 rows already stored stay as the record of the old model.
- Every reader of `two_part_v1_avail` moves to v2: `web/queries.py` (`IF_PLAYS_VERSION`), the
  templates and `cli.py` text naming it, `docs/contracts.md` (first), `model/__init__.py`.
  `trees_v1_avail` must still be written last (the UI shows the newest).
- Reader fallback: a database without v2 rows yet shows "–" / P = 1, as it does today without v1.

**If the rule isn't met:** remove the new columns, `P_EXTRA` and their tests again; keep the script
out too, and merge only the write-up, so the negative result is on record and nobody repeats it.

## Files to touch
- Step 1: `src/real_fpl/features/model_rows.py`, `src/real_fpl/model/train.py` (let `fit_played`
  take a column list; default unchanged), `src/real_fpl/model/evaluate.py` (player bootstrap),
  `scripts/experiment_p.py` (new), `tests/test_features.py`, `tests/test_model.py`,
  `docs/modelling.md` (new section "Start features for P, 003b")
- Step 2: the readers listed above, their tests, and CLAUDE.md's "a model reads only `FEATURES`"
- `PLAN.md` and this file: status lines only

## Acceptance checks
Step 1:
- [ ] `uv run pytest -q` passes. `test_no_feature_sees_the_future` covers `FEATURES + P_EXTRA`, and
      fails if one of the new windows is widened by a match (try it, then undo)
- [ ] Hand-computed tests for each new column, including: a streak broken by a sub appearance, a
      single miss only counted after he starts again, a double and a blank gameweek, a player who
      changed club, an unsettled match
- [ ] `uv run real-fpl build-features`: every existing `model_rows` column is identical to before
- [ ] `uv run real-fpl train --no-write` gives the same report as before
- [ ] The bootstrap helper is tested: resamples players, reproducible with its seed
- [ ] The write-up has every table above, n throughout, and the rule's verdict line by line
Step 2:
- [ ] After `train`, all versions except the two-part pair have identical live `pred_points`, and
      `pred_points_if_plays` (S) is identical between v1 and v2
- [ ] The UI's "if he plays" and `transfers` read v2; nothing in `src/` still reads v1

## Out of scope
- Recalibrating P (003a: gains nothing), changing S, the trees or `FEATURES`
- Any new data source or fetch; 012c's code (after shipping, only check how its bench cover moved)
