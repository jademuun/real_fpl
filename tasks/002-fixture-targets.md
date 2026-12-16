# 002: Rank the best-fixture clubs' players by predicted points

Area: ui   ·   Model tier: sonnet (replanned with the main agent 2026-12-16)

## Goal
On `/best-fixtures`, "Who to buy" should list the players expected to score most in the coming
gameweeks, with the numbers needed to choose between them. Today it filters and ranks on z (points
so far vs the price baseline), which looks backwards: on 2026-12-16 it left out Palmer (3rd-highest
prediction in the league) and listed players ranked around 160th.

## Context
**Decided with Erik (2026-12-16), don't revisit:**
- **Clubs: unchanged.** `queries.easiest_teams`: Σ (6 − FPL difficulty) over the next 5 gameweeks.
- **Players: ranked by predicted points only**, summed over the live model's gameweeks, top 6 per
  club. No blended score: the prediction already includes form, minutes, opponent and the injury
  flag, so adding them again would count them twice.
- z, minutes, xGI/90, ownership and the flag are **columns**. They never filter or order the list.

## Definitions
**Who can appear.** Rows of `queries.season_totals` for the current season, at the club, matching
the position filter, whose `status` is not in `stats.OUT`. Doubtful (`d`) players stay, with their
flag. No minimum minutes and no z > 0 rule. A player with no `player_gw` row this season isn't in
`season_totals` and is left out; accept that.

**Predicted points.** From `queries.predictions_table` for `queries.live_predictions` (the same
numbers as `/predictions`). Sum only its gameweeks ≥ the upcoming gameweek: if the model hasn't been
rerun since the last deadline, a gameweek already played must not count. Sum at full precision and
round only in the template. Ties: higher z, then name. Players without a prediction go last.

**Fallback.** If no predictions exist, or none cover the upcoming gameweek or later, order by z
(highest first, players without a z last), show "–" for predicted points, and say on the page that
the list is ordered by z because there are no current predictions.

**Columns**, in this order:

| Column | Source |
|---|---|
| Player (photo, link, position) | as today |
| Flag | `news` and chance, only when doubtful; empty otherwise |
| Price | current price, `now_cost / 10` from the latest snapshot |
| Predicted | the sum above; the header names the gameweeks covered, e.g. "GW16–18" |
| z | `analyse()["value"]["points"]`, as today; "–" under 270 minutes |
| Minutes | % of his club's last 5 matches, from `stats._recent`, so injury absences don't count |
| xGI/90 | this season; "–" for goalkeepers and under 270 minutes |
| Owned | `selected_by_percent` from the latest snapshot |
| Next 5 | `fixture_row`, as today |

Keep `season_totals`' existing `price` (price at his last match): z and the Stats page use it. Add
the current price and ownership as **new** keys from its `now_status` CTE.

**Page text.** Replace the "already scoring above the baseline" paragraph. Say that clubs are ranked
over 5 gameweeks by FPL's difficulty, but players by predicted points over the gameweeks the model
covers (at most 3), and explain z in a few words. Keep `pred_note`.

## Shape
- `stats.py`: replace `above_line_by_team` (used only here) with a pure function that takes the
  season rows, the z points, `{opta_code: predicted total}` and the clubs, and returns
  `{club: [row, ...]}`. Filtering, ordering and the fallback live there, not in the template.
- `app.py`: the route loads the inputs and calls it. The session stays read-only.
- A why-comment on ranking by predictions and not by z.

## Files to touch
- `src/real_fpl/web/stats.py`, `src/real_fpl/web/queries.py`, `src/real_fpl/web/app.py`
- `src/real_fpl/web/templates/best_fixtures.html`
- `src/real_fpl/web/static/style.css` (only if the table needs it)
- `tests/test_stats.py`, `tests/test_web.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Unit tests: a player with negative z and the highest prediction comes first; each status in
      `OUT` is left out and `d` is kept; a player under 270 minutes can appear, with no z; at most
      6 per club; with no predictions the order is by z
- [ ] Web tests: the page renders with predictions, without a `predictions` table, and with stale
      predictions, where a gameweek already played isn't in the sum
- [ ] On the laptop DB, for each top-3 club the order and totals match `/predictions` for that
      club's players, leaving out the ruled-out ones. Report the three lists
- [ ] `?pos=` and `?clubs=` still work; the Stats page is unchanged

## Out of scope
- How clubs are ranked (005 may later give better ratings than FPL's difficulty)
- The model, `docs/contracts.md`, `transfers`, any LLM call
- Budget or "is he in my squad": that's what `real-fpl transfers` is for
