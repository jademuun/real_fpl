# 007a: Set-piece badges on more pages, and a filter

Area: ui   ·   Model tier: sonnet (planned with the main agent 2026-12-28)   ·   After: 007 (done)

## Goal
Erik finds set-piece roles important to see while choosing players. Show 007's badges wherever he
compares players to buy or checks his squad, let him filter the two big tables to set-piece takers,
and fix the badges being glued together.

## Context
- 007 built everything this needs: `queries.set_piece_view(conn, season)` (None when there is no
  table or no data), `transform/set_pieces.badges(info)` and the `sp_badges` macro in `_macros.html`.
  Risers and the player page already use them: copy that pattern, don't build a second one.
- **Spacing bug:** `sp_badges` joins badges with `-%}`/`{%-`, so `P1` and `C2` render with no space
  between them. Fix in the macro, so every page gets it.
- **Decisions (Erik, 2026-12-28):** badges on My team, Predictions, Players and Best fixtures. Not on
  Stats or Home (short lists, noise). A filter on Players and Predictions.
- Display only, as in 007: no change to predictions, ranking or the transfer advice.

## What to build
1. **Spacing:** one space between badges in `sp_badges`; nothing else in the macro changes.
2. **My team** (`team.html`): badges after the name in both squad tables (rows at lines ~89 and ~132).
   On the pitch cards there is little room: show only the player's **first-choice** roles as one small
   line under the name (e.g. `P1 C1`), no "new"/"lost" there, and nothing when he has none. The full
   badges with changes are in the tables below.
3. **Predictions** (`predictions.html`): badges after the name, before the position.
4. **Players** (`_players_table.html`): badges after the name. It is also returned alone to htmx when
   a filter changes, so the badges must come with that partial response too.
5. **Best fixtures** (`best_fixtures.html`): badges after the name in its player rows.
6. **Filter `sp`** on Players and Predictions, a select next to the existing position filter:
   `Set pieces: any player` (default, no filter) / `any role` / `penalties` / `corners` / `free kicks`.
   - A player matches when he **currently** has a role of that kind at order 1 or 2 (the badges
     shown, not lost ones). `any role` = any of the three kinds.
   - Unknown values count as no filter. With no set-piece data (`set_piece_view` is None) the select is
     hidden and `sp` is ignored, so the tables look as they do today.
   - Players: the value is kept in the htmx form and in the column `sort_url` links, like `pos`.
     Predictions: kept when the model or sort changes, like `pos`.
   - Filter in Python on the rows the query already returns; no SQL change.
   - Put the match rule in `transform/set_pieces.py` (`has_role(info, kind)`), pure and tested.

With no set-piece data, every page must look exactly as it does today (no empty space, no select).

## Files to touch
- `src/real_fpl/transform/set_pieces.py` (`has_role`)
- `src/real_fpl/web/app.py` (pass the badges and the filter to the four pages)
- templates: `_macros.html`, `team.html`, `predictions.html`, `players.html`, `_players_table.html`,
  `best_fixtures.html`
- `tests/test_set_pieces.py`, `tests/test_web.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] The macro puts one space between two badges (a test renders two)
- [ ] My team, Predictions, Players (full page and the htmx partial) and Best fixtures show a
      player's badges when there is data; a pitch card shows only first-choice roles
- [ ] `has_role`: a current P1 matches `penalties` and `any role`; a P2 matches; a lost P1 doesn't; a
      player without info matches nothing
- [ ] `?sp=penalties` on Players and Predictions keeps only those players; `sp` survives a sort link
      (Players) and the model/sort form (Predictions); an unknown `sp` is ignored
- [ ] All four pages render unchanged, with no select, when there is no `set_piece_orders` table and
      when it is empty
- [ ] Manual: `uv run real-fpl serve --port 8001` from the worktree, against the laptop database
      (it has one fetch, GW17): Saka shows `P1 C2` with a space on Players and Predictions, and
      `?sp=penalties` on Players lists 39 players (first and second choices of 20 clubs, as of 28 Dec)
- [ ] `git diff master --stat` shows only the files above and this spec

## Out of scope
- Stats, Home and other pages; the transfers command (done in 007)
- Sorting by set-piece role; the transfer advice; anything in `model/` or `features/`
- Real set pieces taken (its own card)

## Round 2: a change stays visible until FPL changes that role again (Erik, 2026-12-28)
After the reparse, the laptop has fetches for GW3 and GW11-17. FPL's first and second choices last
changed between GW11 and GW14 (12 roles gained since GW11, none since GW14), so 007's 3-gameweek
window showed no change at all. Erik chose: show a change until FPL changes that role again.

**New rule in `transform/set_pieces.analyse`** (replaces the reference fetch, `WINDOW` as a
reference and `MAX_GAP`): for every role (kind and order 1 or 2) the player holds now or held in any
fetch this season, find the final unbroken run of its current state, as 007 already does for "since".
- **Held now**, and the run starts at the season's first fetch: a plain badge (`P1`), no "since":
  he has had it as long as we have data.
- **Held now**, and the run starts later: `P1 since GW13`. Highlighted (the green `ok` style)
  only while fresh, i.e. `since > g - 3` with g = the newest fetch's gameweek; otherwise the normal
  badge style. Drop the word "new": the role may be weeks old.
- **Not held now but held in some earlier fetch:** struck through, `P1 lost GW14` (the run of not
  holding it started at GW14). Shown until he holds that role again. Never held: nothing.
- **Right after a gap:** if the run starts at the first fetch after a gap in the gameweeks (GW11 after
  GW3), the tooltip adds "first seen GW11; no saved data for GW4-10, so it may have changed earlier".
  Work the gap out from the fetches, as `gap_note` does.
- **Pitch cards on My team:** unchanged (first-choice roles held now, no marks).
- **The filter:** unchanged (roles held now).
- **`real-fpl transfers`:** `P1` held from the start, `P1>13` held since GW13, `-P1` lost; `*`
  after any of them while fresh (within 3 gameweeks). Update the tooltip and the Risers note text,
  which still describe "the last few gameweeks".

### Acceptance checks (round 2)
- [ ] `uv run pytest -q` passes; the old reference-fetch tests are replaced, not deleted silently
- [ ] Hand-worked: a role held in every fetch (plain); gained at GW13 (`since GW13`, not fresh at
      g = 17, fresh at g = 15); lost at GW14 (`lost GW14`, still shown at g = 17); gained, lost and
      gained again (since the last gain); a P1 to P2 move (lost P1 and P2 since); first seen right
      after the GW4-10 gap (the tooltip says so)
- [ ] On the laptop database: Barnes and Muniz show `P1 since GW…` on Players, Saka shows plain `P1`
      (if he held it from GW3), and at least one struck-through lost role appears somewhere
- [ ] Files: those already listed above, plus `risers.html` (its note text)

## Round 3: ignore one-fetch glitches (planner, 2026-12-28)
The fetch of 2026-12-19T21:00:28 (GW16) lacks the orders of about 9 clubs (70 roles gone); the fetch
before and the one after are identical to each other. Round 2 reads that as "lost and regained", so
Haaland, Solanke, Barnes and others show a false fresh `P1 since GW16`, and their history reads
"GW16: no role · GW16: P1".

**Rule:** in `analyse`, a player's new state counts only once **two consecutive fetches** show it;
until then he keeps his previous confirmed state. Apply it per player before computing runs, `since`,
`lost`, `fresh` and the history, so all of them see the confirmed states only. The first fetch of the
season is taken as it is. Consequence, on purpose: a real change appears one fetch (about 4 hours)
later, and a glitch in the newest fetch is not shown.

Also: update the `_sp` docstring in `src/real_fpl/cli.py` (it still says "changed in the window").

### Acceptance checks (round 3)
- [ ] `uv run pytest -q` passes
- [ ] Hand-worked: a one-fetch blank between two equal fetches changes nothing (no since, no history
      line); a real change seen in two fetches counts from the first of them; a change seen only in the
      newest fetch is not shown yet; a blip on the first fetch after a gap is handled the same way
- [ ] On the laptop database: Haaland and Solanke show plain `P1` (held since GW3), Barnes `P1 since
      GW12`, and no player's history has two entries in the same gameweek caused by the 19 Dec fetch
- [ ] Files: those of rounds 1-2, plus `src/real_fpl/cli.py` (docstring only)

## Round 4: plain badges everywhere, "gained set pieces" only on Risers (Erik, 2026-12-28)
Erik found the "since"/"lost" marks redundant. Plain badges say who is on set pieces now; the only
change worth flagging is a recent gain, and only on Risers.

- **Every page and `transfers`:** plain badges only (`P1 C2`): no "since", no "lost", no green
  "fresh" style, no `>13`/`-P1`/`*` in `transfers`. The filter and the pitch-card line stay as they are.
- **Risers only:** after the badges, a small tag `gained set pieces` when the player gained a role
  (kind and order 1 or 2, held now) whose confirmed run started within the last **5** gameweeks:
  `since > g - 5`, g = the newest fetch's gameweek. No gameweek in the tag; its tooltip names the
  role(s), e.g. "now first-choice penalty taker". A role held since the season's first fetch never
  counts as gained. If the run starts right after a gap, it counts only if the gameweek after the gap
  is itself within the 5 (so GW11 after the GW4-10 gap counts only while g <= 15).
- **Player page:** keep the history line ("This season: GW3: P1 · GW11: P2") and the gap note; the
  badges above it become plain.
- **Keep in `analyse`:** round 3's confirmation rule (it stops the 19 Dec glitch from looking like a
  gain) and whatever the history and the Risers tag need. Remove code, tests and text that only served
  "lost", "fresh" and the "since" badges; update the Risers note and the badge tooltips.

### Acceptance checks (round 4)
- [ ] `uv run pytest -q` passes; tests for removed behaviour are replaced by tests of the new one
- [ ] Hand-worked: gained at g - 4 shows the tag, at g - 5 doesn't; held since the first fetch never;
      a role gained right after a gap follows the rule above; a lost role shows nothing anywhere;
      the 19 Dec style one-fetch blank causes no tag
- [ ] No page and no `transfers` line shows "since", "lost", strike-through or `*`/`>`/`-` marks
- [ ] On the laptop database (g = 17): Risers tags exactly the players whose role started in GW13-17
      (expected: Davis, Longstaff, Gibbs-White, Kluivert, Mbeumo, from GW14); Barnes and Muniz (GW12)
      get no tag; Belloumi shows plain badges only
- [ ] Files: those of rounds 1-3 only
