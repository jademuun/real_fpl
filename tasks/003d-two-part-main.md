# 003d: Show the two-part v3 model as the main prediction

Area: model, ui   ·   Model tier: sonnet (planned with the main agent 2026-12-20)   ·   After: 003c (done)

## Goal
Show `two_part_v3_avail` as the main predicted points, in the app and the transfer advice, instead of
`trees_v3_avail`. "If he plays" and the chance of playing already come from `two_part_v3_avail`
(003c), so all three numbers then come from one model, and expected points = chance of playing x
points if he plays, always. `trees_v3_avail` and v1 are still written.

## Context
- **Why** (Erik, 2026-12-20): since 003c the main points come from v3's trees and the other two from
  v3's two-part model. Two separately fitted models can disagree. On the GW17 deadline, the main
  points were more than 0.25 above "if he plays" in 22 of 2,049 player-gameweeks (N. Jackson GW18:
  6.88 against 5.10), which can't be right.
- **No loss in accuracy.** The two-part v3 model scores at least as well as v3's trees:
  2025-26 MSE 3.8392 against 3.8479; 2026-27 GW2-15 RMSE 2.136 against 2.138 without and 2.132
  against 2.134 with the injury flag (`train`'s report). The difference is tiny either way; the
  reason is consistency. One thing goes the other way: on 2026-27 with the flag, the two-part
  model's bias is -0.045 against -0.028 for the trees, so it under-predicts a little more.
- **What will change** (stored predictions, deadline GW17, 3-gameweek totals): correlation 0.995, 27
  of the top 30 and 53 of the top 60 are the same, 22 players differ by a point or more. The two-part
  model is more cautious about the ceiling of some near-certain starters (Jackson GW18 4.68 instead
  of 6.88; Gibbs-White GW17 5.11 instead of 6.64).
- **Why the main points can't exceed "if he plays" any more:** `two_part_v3_avail` stores
  P x factor x S as `pred_points` and S as `pred_points_if_plays`, with the injury flag's factor at
  most 1 (`model/availability.factor`). Sums over a double gameweek keep that. **This holds while S
  is not negative.** v3's S isn't clipped (`train.py`, `predict_dc`); it is positive because the
  loss `train` chooses is Poisson, but `GRID` still offers squared error. Write that assumption into
  `docs/contracts.md`; clipping S would be a model change and is out of scope.

## The change
1. **`docs/contracts.md` first:** the UI's main points, "if he plays" and P all come from
   `two_part_v3_avail`; they are now a factor of each other. Say how to switch back.
2. **`model/train.py`:** `SHOWN_VERSION = TWO_PART_V3_AVAIL`. Update the comments around it.
3. **`web/queries.py`:** `IF_PLAYS_VERSION` stays `"two_part_v3_avail"`. Update its comment.
4. **The test that ties them together** (`tests/test_model.py`): it now asserts
   `SHOWN_VERSION == queries.IF_PLAYS_VERSION`. Keep the test that `write_order` puts `SHOWN_VERSION`
   last, but put `SHOWN_VERSION` itself into its fixture dict (today it lists `TREES_V3_AVAIL`, so the
   test would fail), so that it is right for any setting. Keep the test schema test that the app
   reads the shown pair.
5. **Texts:** the templates say "if he plays" is "not a factor of the prediction"
   (`predictions.html` around lines 56 and 83, `player.html` around lines 49 and 55). Now it is: say
   "expected points = chance of playing x points if he plays". **On `predictions.html` only when
   `pred.model_version == if_plays_version`**: its menu can show any version, while "if he plays"
   always comes from `IF_PLAYS_VERSION`, so for any other version keep the old wording. `player.html`
   always shows the newest version, so it needs no condition. Also the README's model paragraph,
   `model/__init__.py`'s docstring, and a dated line in `docs/modelling.md` after 003c's line.
6. **Switching back** to the trees = set `SHOWN_VERSION` to `TREES_V3_AVAIL` and run `train`; the
   test from step 4 then has to allow it again. Say so in the comment.

Nothing else changes: no model, setting, feature or table.

## When it takes effect
After the next `train` run and a restart of the app (the planner does both after the merge). The
transfer advice always reads the newest version, so the planner compares its suggestions before and
after that `train` run.

## Files to touch
- `docs/contracts.md` (first)
- `src/real_fpl/model/train.py`, `src/real_fpl/model/__init__.py` (docstring)
- `src/real_fpl/web/queries.py` (comment only)
- `src/real_fpl/web/templates/predictions.html`, `src/real_fpl/web/templates/player.html`
- `README.md`, `docs/modelling.md` (one dated line)
- `tests/test_model.py`, and `tests/test_web.py` if needed

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Show that the test from step 4 fails with `SHOWN_VERSION = TREES_V3_AVAIL`, then undo that
- [ ] `uv run real-fpl train --no-write` prints the same report as on master (`diff` empty)
- [ ] Read-only, stored predictions, deadline GW17: for `two_part_v3_avail`, `pred_points` is never
      above `pred_points_if_plays` (per match and in `predictions_gw`); report the largest
      difference, which must be at most 1e-9
- [ ] Read-only, the same deadline: report the top 20 players by 3-gameweek total for
      `trees_v3_avail` and `two_part_v3_avail` side by side, and how many are in both. Not judged
- [ ] A test in `tests/test_web.py`: the predictions page shows the new wording for the shown
      version and the old one when another version is picked in the menu
- [ ] `git diff master --stat` shows only the files above and this spec

## Out of scope
- Any change to the models, the injury flag or the advice's logic
- Stopping the trees or v1 from being written
- Running `train` for real, `build-features`, `refresh-predict.sh` or any fetch command
