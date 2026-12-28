# 009: Use the return date in FPL's news, and mark players one yellow from a ban

Area: model, ui   ·   Model tier: sonnet (planned with the main agent 2026-12-29)

## Goal
1. When FPL's news gives a date ("Suspended until 2 Jan", "Hamstring injury - Expected back 16 Jan"),
   treat the player as out for **every** match of his before that date, not only the next one, and
   show it: "out until 16 Jan · misses GW19-20".
2. Mark players **one yellow card away from a ban**, in the app only.

The small version Erik chose on 2026-12-29: a correctness fix, no experiment with a fixed rule.

## Context
- **Today's rule** (`model/availability.py`): prediction x chance/100 at horizon 0 only (all
  horizons for status `u`). So a player out until 16 Jan is predicted as fit for the 2nd and 3rd
  gameweek. Applied through `availability.factor` / `cap` / `train.with_flag`, for every `*_avail`
  version, including the one the app shows (`two_part_v3_avail`).
- **What the news looks like (2026-27, counted 2026-12-29).** 531 distinct texts. Dated ones always
  read `Suspended until D Mon` (34) or `<reason> - Expected back D Mon` (92), plus e.g.
  `Ineligible to face parent club - Expected back D Mon`. No date: `- Unknown return date` (114),
  `- N% chance of playing` (184), loans and transfers (103).
- **How reliable the dates are.** Before the date the player really was out: injuries 52 of 55,
  suspensions 27 of 27. After an "Expected back" date only 11 of 69 played their club's next match:
  the date is a lower bound. Hence: zero before the date, **no change after it** (no raising).
- **How much it matters.** 41 of 92 injury dates covered 2 or more of the club's matches, which
  today's rule gets wrong; suspensions almost always cover one match (already handled).
- **Yellow cards (Premier League rules, league matches only):** 5 yellows within the club's first 19
  league matches = 1-match ban; 10 within the first 32 = 2 matches; 15 by the end = 3 matches.
  Counted by the **club's league matches played**, not by gameweek. On 2026-12-29: 34 players on 4.
- The web code never imports `model/` (see `web/queries.py`), so shared parsing goes in `transform/`.

## 1. Reading the date (pure, `transform/news.py`, new)
`out_until(news, seen_at) -> datetime | None`: the stated date as the start of that day, UTC, from
`Suspended until D Mon` or `Expected back D Mon` anywhere in the text; None otherwise. The year is
the one that puts the date nearest to `seen_at` (the snapshot's time), allowing up to 60 days before
it (a stale text) and the rest after it: "2 Jan" seen on 28 Dec is next year. `seen_at` is the
snapshot's `snapshot_ts`, so it is point-in-time.

## 2. The rule (`model/availability.py`)
- `chances()` also returns the snapshot's `news` and `snapshot_ts`; `attach` adds `out_until` (via
  `transform.news.out_until`) to the rows, beside `chance_next` and `flag_status`. Not a feature.
- The flag now also applies to a row whose fixture kicks off **before** `out_until`, at any horizon.
  There the factor is chance/100 as today, and **0 when `chance_next` is NULL** (a dated flag means
  out). Everything else is as today: horizon 0 always uses the flag, `u` all horizons, rows after the
  date unchanged. `cap` follows the same applicability.
- **One signature, no defaults:** `factor(chance_next, horizon, status, out_until, kickoff)` and
  `cap(p, chance_next, horizon, status, out_until, kickoff)`. Every call passes them: `train.with_flag`
  (`train.py:115`) and the test-stage calls at `train.py:317` (`factor`, used for
  `TWO_PART_AVAIL_VERSION`) and `:318` (`cap`, `TWO_PART_CAP_VERSION`). No caller may keep the old rule.
- The fixture's kickoff is `model_rows.kickoff_utc` (TEXT like `2026-11-23T20:00:00Z`), parsed as
  UTC; no join. A row with no kickoff: not covered by the date.
- `kickoff_utc` is today's value, not the one known at the deadline: a match moved after the snapshot
  can enter or leave a date's cover in the 2026-27 scores. Note this in one sentence in the docs.
- Update the module's comments (they explain the rule) and `docs/modelling.md` with a short section
  "Return dates in the news, 009" (it may only gain lines).

## 3. The check (no rule, just a report in the PR)
Computed by a throwaway script in the scratchpad (not committed). "Old" = the same fitted models
scored with the old rule (horizon 0 only); "new" = with this one. With the laptop database, for the live deadline: the players whose 3-gameweek total in the shown
version changes, old and new totals, sorted by the change. And on 2026-27 deadlines with snapshots,
the squared error of the shown version on rows where the rule changes something, old against new,
with n. No verdict is attached; it's for Erik to see the size of the effect.

## 4. The app
`transform/news.py` also gets pure helpers the web uses:
- `missed_gameweeks(out_until, club_fixtures)`: the gameweeks of his club's not-yet-played fixtures
  that kick off before the date.
- `yellow_risk(yellows, club_matches_played) -> (threshold, cutoff) | None`: the ban he is one card
  from: yellows = T - 1 for T in 5/10/15, with the club's league matches played < 19/32/38
  respectively. Else None. (4 yellows after the club's 19th match is no risk until 9.)

Show, next to the name, on the same pages as the set-piece badges (Risers, player page, My team,
Predictions, Players, Best fixtures), using the newest snapshot:
- **`out until 16 Jan · misses GW19-20`** for a dated flag whose date is still ahead. Consecutive
  gameweeks as a range (`GW19-20`), others listed (`GW19, 21`); a double gameweek counts once;
  no "· misses" part when no fixture is missed. Use the existing warning badge style.
  On My team's pitch cards: only `out until 16 Jan`.
- **`1 YC from ban`**, tooltip e.g. "4 yellow cards: a 5th before his club's 19th league match
  means a one-match ban". Yellows = sum of `player_gw.yellow_cards` this season (league matches);
  club matches played = finished league fixtures of his current club. Not on the pitch cards.
- No snapshot, no `player_gw` rows: nothing shown, pages as before.

## Files to touch
- `src/real_fpl/transform/news.py` (new), `src/real_fpl/model/availability.py`, `src/real_fpl/model/train.py`
  (all three call sites)
- `src/real_fpl/web/queries.py`, `src/real_fpl/web/app.py`, templates `_macros.html`, `risers.html`,
  `player.html`, `team.html`, `predictions.html`, `_players_table.html`, `best_fixtures.html`
- `docs/modelling.md` (new section only)
- `tests/test_news.py` (new), `tests/test_model.py`, `tests/test_web.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes, incl. `test_no_feature_sees_the_future`
- [ ] `out_until` on at least 6 real texts: `Suspended until 2 Jan` seen 28 Dec (next year),
      `Hamstring injury - Expected back 16 Jan`, `Ineligible to face parent club - Expected back 4 Jan`,
      `Ankle injury - Unknown return date` (None), `Knock - 75% chance of playing` (None), a loan text
      (None), and a stale date (seen 20 days after it: same year, in the past)
- [ ] Rule, hand-worked: a dated flag covering horizons 0-2 zeroes the rows before the date and leaves
      the one after it; NULL chance with a date gives 0; an undated flag still applies at horizon 0
      only; `u` unchanged; a fixture without kickoff isn't covered
- [ ] `grep -n "availability\.\(factor\|cap\)" src/` shows every call passing `out_until` and `kickoff`
- [ ] `yellow_risk`: 4 yellows at 17 club matches → (5, 19); 4 at 19 → None; 9 at 25 → (10, 32);
      9 at 32 → None; 14 at 35 → (15, 38); 3 → None
- [ ] `missed_gameweeks` with a double gameweek and a date between two fixtures
- [ ] The pages render with and without snapshots; the two marks appear for a test player
- [ ] The report of section 3 is in the `docs/modelling.md` section (the planner copies it into the PR)
- [ ] `docs/modelling.md` only gains lines; `git diff master --stat` shows only the files above

## Out of scope
- Undated flags (unknown return, % chance): today's rule stays
- Raising anyone after an "Expected back" date; learning the flag as a feature
- Yellow cards in the predictions or the transfer advice; cup cards; red-card bans
- Any new fetching

## Round 2: guard against a very stale text (planner, 2026-12-29)
The 60-day rule reads `Expected back 20 Oct` seen on 28 Dec as 20 Oct next year, which would zero
the player for the rest of the season. It never happened in 2026-27 (4,895 dated snapshot rows: none
older than a week, none more than about 3 months ahead), but the failure would be silent and large.
**Rule:** if the resolved date is more than 183 days after `seen_at`, `out_until` returns None (the
text is treated as stale; today's rule applies).

- [ ] Test: `Expected back 20 Oct` seen 28 Dec → None; `Expected back 16 Jan` seen 28 Dec → 16 Jan
      next year; the section-3 numbers unchanged (re-run the scratchpad script)

## Round 3: a yellow-card marker, and one legend for all marks (Erik, 2026-12-29)
"1 YC from ban" is too long next to a name.

- **Marker:** replace the text with a small **yellow card**: an inline rectangle about the height of
  a capital letter, card yellow, rounded corners, with his yellow-card count inside in small dark
  digits (e.g. `4`). New CSS class in `style.css` (e.g. `.yc-card`), readable in light and dark mode.
  The tooltip stays as it is ("4 yellow cards: a 5th before his club's 19th league match means a
  one-match ban"); add `aria-label` with the same text, since the card itself has no words.
- **Legend:** a section "Marks next to players" at the top of the About page, in `about.html` itself
  (above the README), each marker drawn with the real macros so it always matches the pages:
  `P1`/`P2` penalties, `C1`/`C2` corners and indirect free kicks, `F1`/`F2` direct free kicks (FPL's
  first and second choice takers), `gained set pieces` (Risers: a role gained in the last 5
  gameweeks), `out until 16 Jan · misses GW19-20` (a return date in FPL's news; the predictions treat
  him as out until then), the yellow card (one yellow from a ban: 4 before his club's 19th league
  match, 9 before the 32nd, 14 after), and `⟲ back from injury` (Risers). One plain sentence each.
- **Link:** a small muted link "what do the marks mean?" to `/about#marks`, under the tables or in the
  existing notes of the six pages with marks (Risers, player page, My team, Predictions, Players, Best
  fixtures). Risers' existing note text may be shortened where the legend now says it.

### Acceptance checks (round 3)
- [ ] `uv run pytest -q` passes
- [ ] No page contains the text "1 YC from ban"; a player one yellow away shows the card with his count
- [ ] `/about` has `id="marks"` with all seven markers drawn by the same macros as the pages
- [ ] The six pages link to `/about#marks`
- [ ] Files: those of round 1 plus `about.html` and `static/style.css`
