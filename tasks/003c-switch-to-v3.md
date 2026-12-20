# 003c: Show v3 in the app and the transfer advice

Area: model, ui   ·   Model tier: sonnet (planned with the main agent 2026-12-20)   ·   After: 003b, 017, 005b (done)

## Goal
Make v3 the model the app and the transfer advice use: the main predicted points (`trees_v3_avail`),
"if he plays" and the chance of playing (both from `two_part_v3_avail`), all at the same time. v1 is
still written, so that we can compare and switch back.

## Context
- **Decided with Erik on 2026-12-20.** This is a choice between two models we already have, not a
  new feature, so the one with the better estimate wins. It is easy to undo.
- **The evidence** (squared error, v3 minus v1, both frozen, settings as chosen by `train`):
  2025-26 -0.105 (all three 95% intervals well below 0); 2026-27 GW2-15 -0.026 without and -0.019
  with FPL's injury flag (intervals up to about +0.005 and +0.012). 2025-26 flatters v3 a little,
  because both of its changes were chosen on that season. v1's defender bias, -0.20 on 2025-26, is
  -0.04 in v3.
- **What will change.** For GW17-19 the two models correlate at 0.97, and 24 of the top 30 players
  over 3 gameweeks are the same. The big differences come almost all from `minutes_last`: a player
  who played 90 minutes in his last match after a poor run gets a much higher chance of playing
  (Tarkowski 0.59 -> 0.91), one who missed it a lower one (Konsa 0.53 -> 0.39). Points if he plays
  barely change.
- **Known limit, not fixed here:** v3 reads every 0-minute last match the same way, whether he was
  dropped, suspended or away. FPL's flag catches some of these.
- **Why the three numbers move together** (003b, step 2): mixing v1's points with v3's chance of
  playing made bench cover reward a player for being unlikely to play. In v3 the trees and the
  two-part model share one P, so the three numbers fit together better than in v1.

## How the app picks a version today
- Main points: the version with the newest `created_at` (`web/queries.live_predictions`).
  `train.run` writes `trees_v1_avail` last on purpose (`model/train.py`, "Order matters").
- "If he plays" (`web/queries.if_plays_by_gw`) and the advice's P (`transfers.py`) read
  `queries.IF_PLAYS_VERSION = "two_part_v1_avail"`.

## The change
1. **`docs/contracts.md` first:** the UI shows `trees_v3_avail` and reads S and P from
   `two_part_v3_avail`; v1 is still written. Keep the rule that all three move together, and say how
   to switch back (below).
2. **`model/train.py`:** write `trees_v3_avail` last (every other version first, v1 included). Rewrite
   the "Order matters" comment and the module docstring's step 3.
3. **`web/queries.py`:** `IF_PLAYS_VERSION = "two_part_v3_avail"`.
4. **A test that ties them together:** the version `train.run` writes last and `IF_PLAYS_VERSION`
   come from the same model (both end in `v3_avail`, the first with `trees_`, the second with
   `two_part_`). Switching one without the other then fails a test.
5. **Texts** that name a version: `web/templates/player.html` and `predictions.html` (read the version
   from a variable instead of writing it out), `transform/transfers.py`'s docstring, the README's
   model paragraph, and the comment in `transfers.py` if it names a version.
6. **Switching back** = set both constants back to v1 and run `train`. Say so in a comment next to
   `IF_PLAYS_VERSION` and in `docs/contracts.md`.

Nothing else changes: no model, setting, feature or table. The web code keeps not importing
`model/` (`web/queries.py` says why).

## When it takes effect
The app picks the newest version, so the switch shows only after the next `train` run (on the laptop:
`scripts/refresh-predict.sh`). The planner runs it after the merge, not the implementer.

## Files to touch
- `docs/contracts.md` (first)
- `src/real_fpl/model/train.py`
- `src/real_fpl/web/queries.py`
- `src/real_fpl/web/templates/player.html`, `src/real_fpl/web/templates/predictions.html`
- `src/real_fpl/transform/transfers.py`, `src/real_fpl/transfers.py` (comments and docstrings only)
- `README.md` (the model paragraph)
- `tests/test_model.py`, `tests/test_web.py`, `tests/test_transfers.py` as needed

## Acceptance checks
- [ ] `uv run pytest -q` passes, including the new test from step 4
- [ ] Show that the test fails when only one of the two is switched back to v1, then undo that
- [ ] On a copy of the predictions in the test schema: the newest version is `trees_v3_avail` after
      `train`'s write order, and "if he plays" is read from `two_part_v3_avail`
- [ ] `uv run real-fpl train --no-write` prints the same report as on master (`diff` empty)
- [ ] Before and after, with the stored live predictions and read-only (no `train` run): for the
      deadline GW17, count the player-gameweeks where the main points exceed "if he plays" by more
      than 0.25, for v1 (main `trees_v1_avail`, S of `two_part_v1_avail`) and for v3 (the v3 pair).
      Report both counts; not judged
- [ ] `grep -rn "two_part_v1_avail\|trees_v1_avail" src docs README.md` shows only places that write
      v1, compare against it or describe switching back
- [ ] `git diff master --stat` shows only the files above and this spec

## Out of scope
- Fixing how v3 reads a 0-minute match (suspension, international duty)
- Stopping v1 from being written; deleting old rows
- Running `train` for real, `build-features`, or any fetch command
