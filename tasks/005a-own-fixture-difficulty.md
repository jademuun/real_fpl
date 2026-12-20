# 005a: Our own fixture difficulty, 1-10, instead of FPL's 1-5

Area: model, ui   ·   Model tier: sonnet (planned with the main agent 2026-12-20)   ·   After: 005 (done)

## Goal
Show how hard each fixture is with two numbers from our own club ratings, one for attackers and one
for defenders, everywhere the app and the transfer advice use FPL's 1-5 difficulty today. And have
ratings ready for GW1, before a season's first match, when a whole squad is picked.

## Context
- FPL gives one crude number per match and revises it during the season: 196 of 380 fixtures changed
  between 11 September and 26 November 2026.
- `team_ratings` (task 005, `docs/contracts.md`) has every club's attack and defence rating per
  deadline t, from matches with `gameweek < t`. Nothing reads it yet. It has no rows for t = 1, because the code
  skips deadlines with no match before them and finds seasons through their played matches.
- **First look** (planner, 2026-12-20): FPL's numbers as they were on 11 September against our
  ratings at t = 4, on the 50 matches of GW7-11. Correlation with actual club xG: attack 0.27 ours,
  0.06 FPL's; defence 0.34 ours, 0.23 FPL's. One date only: a good sign, not proof.
- The points models don't change. They never read FPL's difficulty, and 005 showed the ratings don't
  improve them.
- In the transfer advice the outlook is only **printed** (`cli.py`); it doesn't affect which
  transfers are suggested, and must not start to.
- Decided with Erik 2026-12-19/20: two numbers; 1 easiest, 10 hardest; opponent and venue only (the
  player's own club doesn't count); fixed steps of 0.125 xG; `ease = (10 - difficulty) / 7` in the
  advice; used everywhere; GW1 ratings are part of this task; a switch between attack and defence where there is room for one colour.

## Ratings for GW1
In `transform/ratings.py` and `build_ratings` (`features/model_rows.py`):
- **Every season with a previous rated season gets rows at t = 1:** the season's starting ratings, i.e.
  `season_prior` (last season's final ratings; promoted clubs the relegated clubs' mean), divided by
  their geometric means like every other t. `mu` and `home` are last season's final values, and
  `n_matches` is 0. That is what the existing formulas give with no matches.
- **A season counts as soon as it has fixtures and teams**, not only once a match is settled. So the
  deadlines to rate are `decisions` plus (season, 1) for every season in `fixtures`. **Don't change
  `decisions` itself:** the points models start at GW2 on purpose.
- **A cold-start season** (2023-24, or no previous season) still gets no rows until it has a match.
- **A club with no settled match yet at a later t** (postponed GW1) also gets a row: its starting
  rating, `n_matches` 0. It takes part in the fit like the others, where it has no matches to add.
- No other row may change: wherever all clubs already had a match, t >= 2 stays identical.

## The numbers
For a club playing opponent `o`, with o's row of `team_ratings`, and `H_side` = `home` if the club is
at home, else 1/`home`. "An average club" has ratings of 1, so its own rating drops out:

    xg_for_avg     = mu x def_o x H_side      what an average club would create in this match
    xg_against_avg = mu x att_o / H_side      what an average club would concede in this match

    attack difficulty  = clamp( 9 - floor((xg_for_avg     - 1.0) / 0.125), 1, 10)
    defence difficulty = clamp( 2 + floor((xg_against_avg - 1.0) / 0.125), 1, 10)

So attack is 1 from 2.0 xG up and 10 below 1.0; defence is the mirror image.

**Forecast for the actual two clubs**, for the tooltip only: `xg_for = xg_for_avg x att(club)` and
`xg_against = xg_against_avg x def(club)`.

**Which t:** for a match in gameweek g, the newest t in that season with `t <= g`. Upcoming matches
then use the latest ratings, and past ones what was known before them. The transfer advice for
decision gameweek D also caps it: `t <= D`.

**No rating** (a cold-start season's GW1, the opponent has no row at that t, or `team_ratings` is
missing or empty): the difficulties are None. Never fall back to FPL's number: that would mix two scales on one page. A
missing rating of the club itself only blanks the tooltip's forecast.

**Which number a player sees:** FWD and MID the attack difficulty, DEF and GKP the defence one.

## Where the code goes
- `src/real_fpl/transform/difficulty.py` (new, pure, no pandas needed): the formulas above, the choice
  of t, position -> side, and the steps as named constants.
- `web/queries.py`: one loader for the ratings (checks `has_table`), used by `_team_fixtures` and
  `fixture_grid`, and by `transfers.py`, so all of them agree. Each fixture dict gets
  `attack`, `defence`, `xg_for`, `xg_against` in place of `difficulty`.
- `transform/transfers.py`: `ease(difficulty) = (10 - difficulty) / 7`, without the "TEMPORARY" note.
  `club_outlooks` returns an outlook per club **and side**. Weights and gameweeks stay as they are. A
  blank still adds 0 and a double adds two terms. A club with an unrated fixture in the range gets
  None, not a sum that is too low. `_factors` gives each player the outlook of his side.

## The pages
- **Colours:** ten classes replace `.fdr-1` to `.fdr-5`, background / text:
  1 `#375523`/white, 2 `#2e7d32`/white, 3 `#01c964`/black, 4 `#7be8a8`/black, 5 `#d5eedd`/black,
  6 `#f3dadd`/black, 7 `#ff9fb3`/black, 8 `#ff6384`/black, 9 `#d0103f`/white, 10 `#80072d`/white
  (contrast at least 5:1 for each). Plus `.fdr-none`, a neutral grey with a dashed border, for "no
  rating".
- **Player chips** (`fixture_chips`: My team, Stats, Risers, Best fixtures): coloured by the player's
  side, no switch. Put the side on the fixtures in `player_fixtures`, from his position in
  `season_players`.
- **Tooltip on every chip:** opponent's full name, home or away, and kickoff, as on the "All clubs"
  chips today (the Fixtures page's chips have no tooltip yet), plus `attack 2, defence 6 · expected xG 1.9 for, 1.2
  against`, or `no rating yet`.
- **Fixtures:** a switch "Attack | Defence" at the top: links with `?side=attack` / `?side=defence`,
  attack by default and for any other value. The Earlier, Next GW and Later links keep the side.
  Each chip shows the number after the opponent, because ten colours are hard to tell apart.
- **Best fixtures:** the same switch, as a select in the existing form. It decides the ranking, the
  clubs' chips and the numbers in "All clubs". If a position is chosen, that position's side is
  used and the select shows it disabled, so the ranking always matches the players listed.
  Each match counts `11 - difficulty` (1 to 10) in place of `6 - difficulty`. Summing, doubles,
  blanks and tie-breaks stay as they are. A club with an unrated match in the range isn't ranked: it
  goes to the bottom of "All clubs" with `–` for ease and average, because a sum without that
  match would be too low. With no ratings at all, say the difficulty ratings haven't
  been built yet instead of "No fixtures left to rank".
- **Texts:** every explanation that says "FPL's difficulty" (Fixtures, Best fixtures, My team, Stats,
  Risers, the macro and CSS comments) now describes ours in plain words: "how much an average club
  would be expected to create (attack) or concede (defence) against this opponent at this venue, 1
  easiest to 10 hardest". The note on Fixtures about past matches becomes: they show the rating from
  before that match.
- **CLI:** the outlook line prints `–` for None; its header says it is for his position.

FPL's own columns stay in `fixtures` and are still fetched. Nothing displays them any more.

## The check (reported, decides nothing)
`scripts/check_fixture_difficulty.py ARCHIVED_FIXTURES.json.gz DATE`, read-only. Correlation with
actual club xG (the sum of player xG, as in 005), for attack and defence:
1. **Fair:** FPL's numbers from the archived file against ours at the first deadline after DATE (t),
   on GW t+3 to t+7. With a 95% interval for the difference (1,000 draws of whole matches). The one
   usable file is FPL's response of 11 September 2026, `20260911T192348Z-78a6eb9299b4.json.gz`,
   copied from the server's archive to `~/repos/real_fpl-wt/_baselines/005a/` (outside git; the
   next one, 26 November, is too late for t+3 within GW15). So t = 4 and the matches are GW7-11, **the
   same 50 as the first look above**. The write-up must say that this adds the interval and the
   rounded numbers, and is not a second, independent confirmation.
2. **All seasons from 2023-24:** ours against FPL's latest numbers. One correlation per season and
   per lead L = 3, 4, 5, 6, 7: a match in gameweek g is forecast from the ratings at t = g - L, and
   left out where that t has no ratings. FPL's numbers on exactly the same rows. Say clearly that
   they have hindsight here.
3. **Before the season starts:** for 2025-26 and 2026-27 (k and rho were chosen on 2024-25, so leave
   it out), forecast GW1-6 from the ratings at t = 1 alone, next to the ratings at t = g, which had
   seen the matches so far. Overall, and for matches with a promoted club. This shows how good the
   starting ratings are, and how much summer transfers cost, which they can't know about. FPL's
   latest numbers on the same rows, with the same warning about hindsight.

"Ours" means the 1-10 number, and the unrounded xG next to it, to show what rounding costs. Flip the
sign where high means hard, so higher is always better. **On 2026-27 only use `gameweek <= 15`**: later
matches are kept unseen for 016a. Write the result up in `docs/modelling.md`, new section "Our own
fixture difficulty, 005a", with n everywhere. **Only add to that file: the diff against master must
show no deleted lines.**

## Files to touch
- `docs/contracts.md` (first: `team_ratings` is now read by the UI and the transfer advice; which t;
  rows at t = 1 and what `n_matches` = 0 means)
- `src/real_fpl/transform/ratings.py`, `src/real_fpl/features/model_rows.py` (`build_ratings` only)
- `src/real_fpl/transform/difficulty.py` (new), `src/real_fpl/transform/transfers.py`,
  `src/real_fpl/transfers.py`, `src/real_fpl/cli.py`
- `src/real_fpl/web/queries.py`, `src/real_fpl/web/app.py`, `src/real_fpl/web/static/style.css`,
  `src/real_fpl/web/templates/`
- `scripts/check_fixture_difficulty.py` (new), `docs/modelling.md`
- `tests/test_difficulty.py` (new), `tests/test_ratings.py`, `tests/test_features.py`, `tests/test_web.py`, `tests/test_transfers.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Hand-worked tests of both formulas, including the edges: 0.99, 1.0, 1.99 and 2.0 xG give attack
      10, 9, 2, 1 and defence 1, 2, 9, 10
- [ ] Choice of t: a past match uses its own gameweek's t, a future one the newest, the advice never
      a t after D; GW1 uses t = 1
- [ ] Ratings at t = 1, tested without a DB: a returning club starts at its final rating, a promoted one
      at the relegated clubs' mean (both after normalising), `mu` and `home` are last season's; a
      season with fixtures but no match gets exactly its t = 1 rows; a cold start gets none; a club
      whose first match is postponed has a row at t = 2 with `n_matches` 0
- [ ] The t = 1 ratings don't change when every match of their own season is changed
- [ ] On the real data: every `team_ratings` row with t >= 2 is identical before and after
      `build-features`, 2024-25 to 2026-27 have 20 rows each at t = 1, and 2023-24 has none
- [ ] `model_rows` and `target_rows` are identical before and after, and so is the
      `real-fpl train --no-write` report
- [ ] The same fixture gives every club the same difficulty; only the forecast in the tooltip differs
- [ ] A defender's chip and a forward's chip of the same club have different numbers where the two
      sides differ
- [ ] With `team_ratings` missing, and with it empty: every page that shows fixtures returns 200 with
      grey chips, and `real-fpl transfers --free 1` runs and prints `–`
- [ ] Both switches work and survive paging; choosing a position on Best fixtures sets the side; an
      invalid `side` falls back to attack
- [ ] Best fixtures: a club with one unrated match is listed last with `–`, never ranked on a partial
      sum
- [ ] Outlook tests: a double, a blank, an unrated fixture, and a club whose two sides differ
- [ ] `real-fpl transfers --free 1` suggests the same transfers as before; only the outlook differs
- [ ] `grep -rniE "fpl.*(difficulty|rating|fdr)|(difficulty|rating|fdr).*fpl" src/real_fpl/web/*.py
      src/real_fpl/web/templates src/real_fpl/web/static/style.css src/real_fpl/transform
      src/real_fpl/cli.py`, each hit read by hand: no text claims the shown number is FPL's
- [ ] No page writes to the database: the UI keeps its read-only session
- [ ] The check's tables are in `docs/modelling.md`, and that file has no deleted lines

## Round 2: Erik's feedback on the pages (2026-12-20)
The first build (up to 86c5c97) is reviewed. This round changes only how things are shown: no
difficulty number, rating or prediction may change. Where it differs from "The pages" above, this
section wins.

**1. The number on every chip.** Two players of one club can have different colours for the same match
(Fulham away is attack 7 for a midfielder, defence 6 for a defender), and the colour alone doesn't
say why. So every chip, the small ones too, shows its difficulty number after the venue, as the
Fixtures page does (`–` without a rating). Predicted points stay on their own line below, in bold, so
the two can't be confused. Widen the small chips if the text doesn't fit; nothing may be cut off.

**2. Calmer middle colours.** 5 and 6 are average fixtures but look like "good" and "bad". Make both
nearly grey: 5 `#e4e9e5`/black, 6 `#ece6e6`/black. Green then means 4 or lower, red 7 or higher.
`.fdr-none` must still look different from them (it keeps its dashed border), and the texts that say
"grey = no rating" (`team.html`, `risers.html`) become "dashed border and – = no rating yet".

**3. Best fixtures in two parts.** In place of the single "Who to buy":
- **"Attack: midfielders and forwards"**: the top N clubs by attack difficulty over the next 5
  gameweeks, and from each the 5 MID and FWD with the most predicted points.
- **"Defence: defenders and goalkeepers"**: the top N clubs by defence difficulty, and from each the
  5 DEF and GKP with the most predicted points.
- Each part ranks the clubs on its own, so a club can be in both, one or neither. Club chips use the
  part's side. "Clubs" (N, 3 by default) applies to both.
- The position filter stays: choosing MID or FWD shows only the attack part with that position, DEF
  or GKP only the defence part.
- The select for attack or defence at the top goes. "All clubs, easiest first" stays one table at the
  bottom, with an "Attack | Defence" link switch beside its heading (`?side=`, which keeps `pos` and
  `clubs`, and jumps back to that table). With a position chosen, the table follows its side and the
  switch is hidden.
- `stats.best_buys_by_team` takes the positions to include, so the limit of 5 applies after that
  filter.
- **`z` is always fitted on all positions**, also when one is chosen. This changes today's behaviour,
  where the filter also narrows the fit and moves every `z`. It then equals Stats without a filter.
- The intro explains both numbers (create for attack, concede for defence), not just one side.
- The filter form carries `side` as a hidden input, so changing the position or the number of clubs
  doesn't reset the bottom table.

**4. Injury news under the name.** On Best fixtures the "Flag" column goes. A doubtful player gets a
small line under his name: the badge ("doubtful 75%") and the news in small grey text, cut off with
"…" at one line and in full in the tooltip. It must not make the table wider than the same table
without news.

**5. Why fewer than 3 predictions.** The model predicts 3 gameweeks from the deadline it ran before.
Run before GW16, it covers GW16-18, so once that deadline has passed only GW17 and GW18 are left to
show. That is correct but looks like a bug. So My team and Best fixtures say it **above** their tables
when the predictions cover fewer gameweeks than they could: covered < min(3, gameweeks left in the
season), counted from the upcoming one. One line, naming every missing gameweek of those 3:
"Predictions were made before GW16, so they end at GW18. Run `scripts/refresh-predict.sh` to see
GW19." (or "GW18–19", and so on).
- It replaces the "They are out of date" sentence in `pred_note`. The rest of `pred_note` (model, made
  before, covers) stays below the tables. Update the test that looks for "out of date".
- Nothing is shown when they cover all they could. With no predictions at all, only the existing
  "No predictions yet" note appears.

Files: `web/app.py`, `web/queries.py`, `web/stats.py`, `web/templates/`, `web/static/style.css`,
`tests/test_web.py`, `tests/test_stats.py`.

Checks for this round:
- [ ] `uv run pytest -q` passes; contrast of the two new colours is at least 5:1
- [ ] Attack lists only MID and FWD, defence only DEF and GKP; the two rank their clubs separately (a
      test where the top club differs); 5 per club after the position filter
- [ ] Each value of the position filter, and an invalid one; the bottom switch keeps `pos` and `clubs`, and
      the form keeps `side`
- [ ] With `team_ratings` missing or empty, and without predictions, the page still returns 200 and
      says why
- [ ] A player's `z` is the same with and without a position filter
- [ ] The line about predictions, by tests (the live data may be fresh): 3, 2, 1 and 0 of the next 3
      covered; no predictions; GW37 upcoming with predictions reaching GW37 (shown, names GW38) and
      reaching GW38 (not shown)
- [ ] A long injury text doesn't widen the table (screenshot at 1250 px), and the small chips aren't
      cut off on Stats, Risers and Best fixtures
- [ ] Every difficulty number on Fixtures is the same as at 86c5c97

## Out of scope
- Letting the outlook influence the suggested transfers (012d)
- Adjusting the starting ratings for summer transfers; changing K, RHO or any rating at t >= 2; points
  predictions for GW1
- Changing the points models or the predictions; deleting FPL's columns
