# 003a: Diagnose P(plays) calibration (step 1: measure, no fix)

Status: todo   ·   Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-14)

## Goal
Find out whether the two-part model's P(plays) is too low for regular starters, by how much,
and why. **This task measures and reports; it changes no prediction.** The fix (003b) is decided
with Erik from this report. P matters twice: it multiplies every two-part prediction (P × S), and
it drives 012c's bench cover.

## Context
**The evidence (Erik's squad, live GW15, 2026-12-14), no FPL flags on any of them:**

| Player | Featured (>0 min) this season | Last 5 | P |
|---|---|---|---|
| Vuskovic | 15/15 | 5/5 | 0.84 |
| De Cuyper | 15/15 | 5/5 | 0.90 |
| Calafiori | 14/15 | 4/5 | 0.66 |
| Bogle | 14/15 | 4/5 | 0.86 |
| Haaland | 15/15 | 5/5 | 0.96 |

Summed over the XI this implies ~1.2 starters missing per gameweek; their record says ~0.35.
Even certain starters never exceed ~0.97. Fifteen players is a hint, not proof.

**How P is built:** `fit_played` / `predict_played` in `src/real_fpl/model/train.py`: a
`HistGradientBoostingClassifier` on `FEATURES`, label `actual_minutes > 0`, size chosen by
validation log loss. `two_part_v1_avail` multiplies it by FPL's flag (`model/availability.py`).
`train` already prints a calibration table (`evaluate.calibration`: 10 equal-count buckets), but
most rows are fringe players, so regulars are pooled into the top bucket and a gap like 0.84 vs
1.0 averages away. Only the live `decision_gw` is stored in `predictions`, so past live P can't
be compared with outcomes; use `train`'s validation and test seasons (season-based split, as
always, never random).

## What to measure (on validation and test seasons; report both)
1. **Fine calibration at the top**: bins of raw P 0.50–0.70, 0.70–0.80, 0.80–0.85, 0.85–0.90,
   0.90–0.95, 0.95–1.00: n, mean P, actual share with minutes > 0.
2. **Regulars**: rows where the player is a regular by **features only** (no leak): e.g.
   `minutes_l4 ≥ 75` (it's an average over his last 4 listed matches, `model_rows.py`) and
   `start_rate ≥ 0.8`. Mean P vs actual, and the same fine bins.
3. **By horizon** 0 / 1 / 2: mean P vs actual (for everyone and for regulars).
4. **Where the doubt comes from**: permutation importance of the P classifier on validation
   (log loss); and for the live rows of Vuskovic (`p…` codes from `players`), Calafiori and
   Haaland: their feature values next to the median regular's, and P.
5. **What the label counts**: share of training rows with 0 minutes, split by: in the club's
   matchday squad but unused vs. not listed at all (if the data can tell them apart), so we know
   whether fringe/absent rows are dragging regulars' P down.
6. **What it costs**: on the test season, Poisson deviance of `two_part_v1` for regulars vs all,
   and the same with P replaced by the actual top-bin rate (an upper bound on what fixing P could
   buy). Squared error alongside; never MAE.

## Shape
- Add reusable helpers to `src/real_fpl/model/evaluate.py` (`calibration_bins(y, p, edges)`,
  a `regular` mask built from features) and print items 1–3 in `train`'s report, so the check
  stays visible on every future run.
- Items 4–6 in a one-off script `scripts/diagnose_p.py` (committed: it's the evidence), run with
  `uv run python scripts/diagnose_p.py`.
- Write the findings, with the tables, to a new section of `docs/modelling.md`
  ("P(plays) calibration, 003a"), ending with 2–3 candidate fixes and what each would change,
  e.g. new features (starts in the last N, consecutive starts), a calibration step fitted on the
  validation season (isotonic / Platt), or both. Don't implement them.

## Files to touch
- `src/real_fpl/model/evaluate.py`, `src/real_fpl/model/train.py` (report only, no change to
  what is fitted or written), `src/real_fpl/cli.py` if the report printing lives there
- `scripts/diagnose_p.py` (new), `tests/test_evaluate.py` (or the existing evaluate tests)
- `docs/modelling.md`, `PLAN.md` (this task's status line only)

## Acceptance checks
- [ ] `uv run pytest -q` passes; `test_no_feature_sees_the_future` still passes
- [ ] Tests for `calibration_bins` (edges, empty bins) and the regular mask (uses features only)
- [ ] `uv run real-fpl train` runs (this writes the laptop DB, allowed for a model task; nothing
      else may be running) and its report shows the fine bins, regulars and horizon tables
- [ ] Predictions written by this `train` run are identical to before (same model, same data):
      compare `pred_points` for the live decision_gw before/after, max abs difference ≈ 0
- [ ] `docs/modelling.md` section with items 1–6 and the candidate fixes; the PR summarises it

## Out of scope
- Any change to the P model, its features, or the predictions (that's 003b, after the debrief)
- 012c's bench cover code
