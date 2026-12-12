# 010: "Points if he plays" next to each prediction

Status: todo   ·   Area: model + ui   ·   Model tier: sonnet (planned with the main agent 2026-12-12)

**Start only after 001 (Risers) and 003 (two-part model) are merged into `master`**; rebase
this branch onto `master` first. It builds on 003's code and touches the same web files as 001.

## Goal
For each predicted match, show the expected points *if he plays* (S, the two-part model's
points-if-played part) next to the prediction. It answers "how good is he when he's on the
pitch?", which matters most for injured or rotated players whose prediction is near 0.

## Context
Decisions (made with the human; don't revisit):
1. **It's "if he plays", not "if fit".** The two-part model is P(plays) × S. An injured
   player's features (e.g. `minutes_l4` = 0) already lower P, so the prediction without the
   injury flag still isn't "if fit". S is the clean number. Label it "if he plays" everywhere.
2. **The UI keeps showing `trees_v1_avail`** as its prediction (the newest `model_version`,
   unchanged). S comes from `two_part_v1_avail` at the same `season` and `decision_gw`. The
   two numbers come from different models and are **not** meant to multiply. Say so in a
   tooltip/footnote ("from the two-part model; not a factor of the prediction"). Where no S
   exists (no two-part row for that player/fixture/deadline), show "–".
3. **Contract change first** (`docs/contracts.md`, in this PR): add to `predictions`
   `pred_points_if_plays REAL` (NULL allowed: only two-part versions fill it; full precision,
   displayed to one decimal like `pred_points`). Add it to `predictions_gw` as the sum over
   that gameweek's matches (a double gameweek = "if he plays both"), NULL for a blank
   gameweek or a version without it.
4. **Existing databases already have the table**, and `CREATE TABLE IF NOT EXISTS` won't add a
   column. `ensure_schema` must `ALTER TABLE predictions ADD COLUMN pred_points_if_plays REAL`
   when it's missing, and recreate the view (`DROP VIEW IF EXISTS` + create). Explain why in
   a comment. Old rows keep NULL, which is correct.
5. `write_predictions` takes an optional S per row. Rows written without it store NULL, so
   baselines and trees calls don't change. In `train.py`, pass S (the `fit_if_played`
   model's prediction on the live rows, clipped at 0) for `two_part_v1` and
   `two_part_v1_avail`. The flag doesn't change S: it acts on P only.

Where it shows (keep it to these):
- Player page (`player.html`): the per-match prediction list gets an "if he plays" column.
- Predictions page (`predictions.html`): an "if he plays" column for each gameweek shown,
  from `predictions_gw`.
- Not on My team, Best fixtures, Players or Stats (a later choice).

The UI opens the DB read-only. A DB without the new column (not yet rebuilt) must still render,
showing "–". Check for the column the way `_has_table` checks for tables.

## Files to touch
- `docs/contracts.md` (first commit after this spec)
- `src/real_fpl/model/predictions.py`, `src/real_fpl/model/train.py`
- `src/real_fpl/web/queries.py`, `src/real_fpl/web/app.py`
- `src/real_fpl/web/templates/player.html`, `src/real_fpl/web/templates/predictions.html`
- `tests/test_model.py`, `tests/test_web.py`
- `PLAN.md` (only this task's status line)

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Test: `ensure_schema` on a DB with the *old* `predictions` table adds the column, keeps
      the old rows (NULL S), and running it twice is harmless
- [ ] Test: `predictions_gw` sums S over a double gameweek and gives NULL for a blank one
- [ ] Test: the player page and the predictions page render "–" when there's no S, and the
      value when there is; and they render against a DB whose `predictions` lacks the column
- [ ] `uv run real-fpl train` (DB via `REAL_FPL_DB`), then
      `SELECT model_version, COUNT(pred_points_if_plays) FROM predictions WHERE decision_gw =
      (SELECT MAX(decision_gw) FROM predictions) GROUP BY 1` shows S only for the two
      two-part versions; `trees_v1_avail` is still the newest `model_version`
- [ ] `uv run real-fpl serve`: a flagged player's page shows a near-0 prediction with a
      sensible "if he plays" value (name him and both numbers in the report)

## Out of scope
- Making the two-part model the UI default (decided against for now)
- Showing P(plays) / "chance to play" in the UI
- My team, Best fixtures, Players, Stats pages; the three-part model
