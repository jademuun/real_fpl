# 012f-a: Free hit page (teams on a pitch, computed on demand)

Area: ui   ·   Model tier: sonnet (planned with the main agent 2026-12-28)   ·   After: 012f (merge master in first)

## Goal
A page `/team/free-hit`, linked from My team, that shows the free hit comparison from 012f and
draws the chosen free hit team on the same pitch as My team, so Erik sees which players a free
hit keeps and which it buys.

## Context
**Decided with Erik (2026-12-28), don't revisit:**
- **Computed on demand, not stored.** The route calls 012f's solver with the request's
  read-only connection. No new table, no `train` change, no `docs/contracts.md` change. Why:
  `train` stays about the model (it must not depend on the tracked team), and a settings change
  in `config/advice.yaml` shows on the next page load. Cost: ~1–3 s per view, accepted.
- **Its own page, not a section of `/team`**, so My team stays as fast as it is.
- Two teams per gameweek (main, differential) and three gameweeks (D..D+2), as in 012f.

## Definitions

**Calling the solver.** Add `freehit.solve(conn, now) -> dict`: `_solve(load_squad(conn, now),
None)`, nothing more. It must **not** catch the `REFRESHING` errors: only `load_and_solve` (CLI)
keeps turning them into `NoData`. So a missing table or lock from the request's connection
reaches the app's existing `data_refreshing` handler (503 page) like every other page. The CLI
must keep working unchanged.
- Always call it with no gameweek (all three are computed anyway); the route picks the
  gameweek from `result["gameweeks"]` itself, so a bad `?gw=` can never raise.
- `freehit.NoData` (no team, no predictions, unmapped pick) → the page renders an empty state
  showing its message, status 200.
- `psycopg.errors.UndefinedColumn` (predictions built before `pred_points_if_plays` existed) →
  the same empty state with "predictions need a rebuild (`build-features` + `train`)", status
  200; My team copes with that column missing, so this page must not 500 on it.
- Money (`cost`, `budget`, `bank`) is in **tenths**: divide by 10 for £m, display only.
- If a field below is missing from the result, add it in `freehit.py`, not in the route.

**Route** `GET /team/free-hit?gw=N&team=main|diff`.
- `gw`: a gameweek present in `result["gameweeks"]`; otherwise (missing, not a number, outside
  the window) use `result["show_gw"]` (the week with the largest `row["main"]["gain"]`).
- `team`: `main` (default) or `diff`; anything else → `main`.
- A team that is None in the result (no legal team): dashes in its table cells (and in
  "Differential costs"), and a line "No legal team for this gameweek" instead of the pitch.

**Page content, top to bottom.**
1. Title "Free hit", one muted line: decision GW, budget (£m), "values = best XI + captain +
   bench cover, in predicted points", and the chip note per gameweek from 012f.
2. Comparison table, one row per window gameweek: `GW | Your squad | Free hit | Gain |
   Differential | Gain | Differential costs`, one decimal, gains signed (+/−). The row of
   `show_gw` gets a highlight class. Each GW cell links to `?gw=N&team=<current team>`.
3. Switch links: "Main · Differential" for the shown gameweek (the current one marked with
   `aria-current`), plus one muted line explaining the differential with the numbers from
   settings: "At most {max_starters} starters owned by more than {owned_above} %".
4. The pitch for the chosen team and gameweek: one line per position (GKP, DEF, MID, FWD), then
   the bench, reusing My team's CSS classes (`pitch`, `pitch-line`, `pick`, `pick-shirt`,
   `kit-big`, `armband`, `bench`, `bench-pick`). Per card: kit (`kit_id(club short name)`),
   name, linked to `/player/{opta_code}`; captain armband "C"; price (£m, the 012f cost);
   predicted points for that gameweek, one decimal; owned %; a visible mark (class
   `pick-kept`, text "in squad" in the card's title and a small badge) if the player is in the
   current squad. Write the card as a macro in the new template; don't change `team.html`'s
   `card` (its fields differ: gw_points, multiplier, subs).
5. One summary line under the pitch: "Keeps K of your 15, buys 15−K; costs £X.Xm of £Y.Ym".

**Link from My team.** In `team.html`, only when a squad exists, one line under the bench:
`<a href="/team/free-hit">Free hit options →</a>` with a muted note "computed when you open
it, takes a few seconds". The nav stays as it is (the page belongs to My team; mark "My team"
as current there too: extend the existing `aria-current` condition with
`path.startswith("/team/")`).

**Explain why in comments** (project rule): why on demand, why the request's connection.

## Files to touch
- `src/real_fpl/web/app.py` (route)
- `src/real_fpl/web/templates/free_hit.html` (new)
- `src/real_fpl/web/templates/team.html` (the link only)
- `src/real_fpl/web/templates/base.html` (the `aria-current` condition only)
- `src/real_fpl/web/static/*.css` (only new classes: `pick-kept`, highlight row, if needed)
- `src/real_fpl/freehit.py` (only to expose `solve(conn, ...)` / missing fields)
- `tests/test_web.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes.
- [ ] Tests in `tests/test_web.py`. **Route tests monkeypatch `freehit.solve`** with a canned
  result (a helper in the test file that builds a dict of exactly `_solve`'s shape: 3
  gameweeks, main and diff teams of 15 players each, with at least one player only in the
  differential and one only in the main team). Why: the solver is already tested in
  `tests/test_freehit.py`, and a database fixture for a full 15-man squad with snapshots,
  bank, transfers and two prediction versions is large and brittle. Cases:
  - 200; the table has 3 gameweek rows; the pitch has 11 + 4 cards and exactly one captain;
    the "only in main" player is shown and the "only in differential" one is not;
  - `?team=diff`: the "only in differential" player is shown and the "only in main" one is not;
  - `?gw=<another window gw>` shows that week; `?gw=999`, `?gw=abc` and `?team=xyz` fall back
    to `show_gw` / main with 200;
  - a canned result whose diff is None: dashes and the "No legal team" line, 200;
  - `solve` raising `freehit.NoData`: 200 with the empty-state message;
  - one test **without** the monkeypatch on the existing team fixture (`_add_team`, which has
    an unmapped pick): 200 with the empty state, proving the real `NoData` path;
  - `/team` shows the "Free hit options" link when there is a squad, and not when there isn't.
- [ ] Run the UI from the worktree on the laptop DB: `/team/free-hit` loads in a few seconds,
  the numbers match `uv run real-fpl free-hit`, and the default gameweek is the best-gain one.
- [ ] No database writes (the request connection is read-only already; don't open another).

## Out of scope
- Caching results, background jobs, any stored table.
- A Gemini call or the 012e button.
- Changing the solver, values or settings (that is 012f).
- Redesigning My team or its `card` macro.
