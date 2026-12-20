# 007: Set-piece takers, shown beside the player (not a model feature)

Area: ingest, ui   ·   Model tier: sonnet (planned with the main agent 2026-12-20)

## Goal
Store FPL's order of penalty, corner and free-kick takers at every fetch, and show it where Erik
decides on players: who is on set pieces now, and who **gained or lost** a role recently. A change
is what the model can't know yet: it learns from past matches, so it lags when a new signing takes
over penalties or the usual taker is out.

## Context
- **Why not a model feature (decided 2026-12-20).** The order only exists point-in-time in our saved
  player lists. Past seasons have end-of-season values only (a leak), and 2026-27 has the gap
  (GW3, then GW11 on; see `player_snapshots`). Nearly all training rows would be empty. Revisit with
  004a, once a whole season is saved.
- **Partly already in the predictions.** A regular penalty taker's xG includes his penalties. The
  badges inform; they don't add points. Say so in the tooltip.
- **Decisions (Erik, 2026-12-20):** show the current role and the recent change; display only, not in
  the transfer advice (Gemini prompt) yet; on Risers, the player page and the `transfers` command.
- **Where the data is.** FPL's bootstrap has, per element, `penalties_order`,
  `corners_and_indirect_freekicks_order` and `direct_freekicks_order` (1 = first choice, null = none).
  Nothing parses them today. Every bootstrap is archived (`raw_fetches` + `data/raw/`), but the
  files are only on the server; the laptop has no `data/raw/`.
- **The archive has the same gap.** `raw_fetches` (a copy of the server's) has bootstrap fetches only
  on 2026-09-11 (3, GW3) and from 2026-11-26 on; nothing in between. So the reparse will give GW3 and
  then GW11 on, and the player page's "no saved data" note will show this season.
- **Not in `player_snapshots`.** That table is append-only: old rows can't get new columns filled.
  A table of its own, refilled from the archive, keeps the history complete.
- `fpl_source.reparse_entry` is the pattern for reading the archive (`raw_fetches` → file → transform).

## The table (write the contract in `docs/contracts.md` first)
`set_piece_orders (fetched_at, season, gameweek, opta_code, penalties_order, corners_order,
direct_fk_order)`, PK (`fetched_at`, `opta_code`).
- `fetched_at` is the `raw_fetches.fetched_at` of the bootstrap it was parsed from, **in both
  paths below**, so the live fetch and a later reparse produce the same key and never duplicate.
- One row for **every** element with an `opta_code`, roles or not: a player without a role in a
  fetch is a row with three NULLs, which is how a lost role is seen.
- `gameweek` = `players.current_gameweek(bootstrap)`; it is None after a season ends (and possibly
  before it starts), and is stored as NULL. Orders are INTEGER, NULL when FPL has none.
- Derived from raw, so `db.upsert()`, not append-only, and re-running is safe.
- A pure function in `transform/players.py`: `set_piece_rows(bootstrap, season, fetched_at)`.

## Filling it
1. **Live:** in `fpl_source.ingest_snapshot`, after the `player_snapshots` append, inside the same
   kind of try/except as the deadlines (a failure warns and rolls back, never costs the snapshot).
   **`fetched_at` must be the exact one recorded for this bootstrap**, never looked up afterwards
   (a caller may pass in an older bootstrap) and never `now()`: a wrong key would overwrite another
   fetch's rows with today's roles. So: `Fetcher._record` keeps the `fetched_at` it inserted (e.g.
   `self.last_fetched_at`); `fetch_bootstrap` returns it alongside the bootstrap; `ingest_snapshot`
   takes it as an argument. If it is None (no connection to record with, or a bootstrap passed in
   without one), skip the set-piece rows with a warning. Tests insert the `raw_fetches` row or pass
   `fetched_at` themselves. Update every caller of `fetch_bootstrap` / `ingest_snapshot`.
2. **Past:** new command `real-fpl reparse-set-pieces [--season 2026-27]` (default: current season),
   no network, like `reparse-entry`. Reads every archived bootstrap with status 200. A bootstrap
   belongs to a season if the year of its first event's `deadline_time` is the season's first year;
   others are skipped. Missing files are counted and reported, not fatal. Prints, per gameweek, how
   many fetches it stored (fetches with no current gameweek counted on a line of their own).

## What the UI shows
A **role** = an order of 1 or 2 for one of the three kinds (3 and up is not shown). Labels: `P1`/`P2`
penalties, `C1`/`C2` corners and indirect free kicks, `F1`/`F2` direct free kicks. Tooltip: what the
label means, and "already partly in the prediction: a penalty taker's xG includes his penalties".

**Current** = the player's row at the newest `fetched_at` of the season. Fetches with a NULL
`gameweek` are ignored by everything in this section.

**Recent change**, with W = 3 (the same window as Risers): let g = the newest fetch's `gameweek`;
the reference is the newest fetch with `gameweek <= g - 3`. If there is none, **or its gameweek is
below g - 5** (the gap would make "recent" span many gameweeks), no change is shown. A change is a
role (kind and order 1 or 2) present now and not at the reference ("new"), or the other way round
("lost"). "Since GWx" is the gameweek where the **final unbroken run** of the current state began
(a role gained, lost and gained again after the reference counts from the last gain). A player with no row at the reference fetch (new to
the season) counts as "no role" then.

- **Risers:** badges beside the name; a new role highlighted (e.g. "new P1 since GW14"), a lost one
  struck through or muted. Same style as the existing badges there.
- **Player page:** the badges, plus a short history this season: one line per change of his roles,
  with the gameweek it first appeared, e.g. "GW11: P1, C2 · GW14: P2". A note when the season's
  fetches skip gameweeks ("no saved data for GW4-10"), worked out from the fetches, not hard-coded.
- **`real-fpl transfers`:** it prints plain lines, not a table. Add `SP <badges>` after the club on
  each squad line and on both the IN and the OUT player of each candidate line, with `*` after a role
  that changed in the window; nothing when the player has no role. Not passed to the Gemini prompt.
- **No data** (table missing or no rows for the season, e.g. the laptop before the server ran it):
  no badges, no history, no error, and the rest of the page as before. Check with `_has_table`; never
  probe by catching an error.

Put the "current" and "change" logic in one pure function (`transform/set_pieces.py`), used by all
three places.

## Files to touch
- `docs/contracts.md` (new section, first)
- `src/real_fpl/db.py` (table), `src/real_fpl/transform/players.py` (`set_piece_rows`)
- `src/real_fpl/transform/set_pieces.py` (new: current roles and changes, pure)
- `src/real_fpl/sources/fpl.py` (live path + reparse), `src/real_fpl/cli.py` (command, `SP` column)
- `src/real_fpl/web/queries.py`, `src/real_fpl/web/app.py`, templates `risers.html`, `player.html`
  (and `_macros.html` if the badge is a macro), `src/real_fpl/transfers.py` if the column needs data there
- `tests/fixtures/bootstrap_set_pieces.json` (new, small, hand-made: the existing sample has no roles)
- `tests/test_transforms.py`, `tests/test_set_pieces.py` (new), web and CLI tests as they exist

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] `set_piece_rows`: one row per element with an `opta_code`, NULL orders kept NULL, `gameweek` set
- [ ] Live path: a fetch stores rows keyed on the archived bootstrap's `fetched_at`; a failure in it
      leaves the `player_snapshots` append committed (test with a forced error)
- [ ] Reparse twice over the same archive gives the same rows (no duplicates); it skips a bootstrap of
      another season and counts a missing file without stopping
- [ ] Change logic, hand-worked: a gained P1, a lost P1, P1 → P2 (lost P1, new P2), no reference fetch
      (no change shown), a reference below g - 5 (no change shown), a player new to the season,
      gained-lost-gained ("since" = the last gain), fetches with NULL `gameweek` ignored
- [ ] Live path with no `fetched_at` (None): no set-piece rows, a warning, snapshot stored
- [ ] Risers, player page and `transfers` render with no `set_piece_orders` table and with an empty one
- [ ] `player_snapshots` and its triggers unchanged; nothing in `features/` or `model/` changed
- [ ] `git diff master --stat` shows only the files above and this spec

## Rollout (after merge, Erik at home from 27 Dec)
On the server: deploy master, `uv run real-fpl reparse-set-pieces`, check the per-gameweek counts
(expected: GW3, then GW11 on). Then on the laptop: `scripts/pull-db.sh` and look at Risers. Until then the laptop
shows no badges.

## Out of scope
- Any model feature or change to `model_rows` (revisit with 004a)
- The transfer advice / Gemini prompt (a later 007a if wanted)
- The players table, other pages; any new fetching; FPL's `*_text` fields
- Filling the GW4-10 gap in `player_snapshots`
