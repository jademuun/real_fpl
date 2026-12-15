# 014: European and cup matches (who played midweek)

Status: review   ·   Area: ingest   ·   Model tier: sonnet (planned with the main agent 2026-12-15)

## Goal
Know when our clubs play outside the Premier League and **who played, for how many minutes**, for
this season and the two we train on. It's the input for rest and rotation in 003b. No match
statistics (goals, xG, cards) are stored, and no model changes here. It also fills in the missing
**birth dates**, so that 003b can use age.

## Context
**Source:** the Premier League's own API (`footballapi.pulselive.com`), already approved in
`docs/data-sources.md`; `pl_fetcher()` in `http.py` exists but nothing uses it yet. Public, no
login, undocumented. Checked live 2026-12-15 (37 requests):
- `/fixtures?comps={c}&compSeasons={s}&page=0&pageSize=500&sort=asc`: the whole competition in one
  response (at most 189 matches seen). `/fixtures/{id}?altIds=true`: one match, with line-ups.
- Season ids (`compSeasons`):

  | Competition | comp | 2024-25 | 2025-26 | 2026-27 |
  |---|---|---|---|---|
  | Champions League `UCL` | 2 | 737 | 813 | 846 |
  | Europa League `UEL` | 3 | 738 | 814 | 847 |
  | Conference League `UECL` | 2247 | 763 | 827 | 860 |
  | FA Cup `FAC` | 4 | 773 | 829 | 861 |
  | League Cup `EFL` | 5 | 733 | 812 | 843 |

- 487 matches involve that season's Premier League clubs. Team `id` = our `teams.pl_team_id` (20 of
  20 clubs in every season). Players carry `altIds.opta` = `opta_code` (all of them, in 14 sampled
  matches).
- `status`: `C` finished, `U` upcoming, `L` live. Ids arrive as floats (`737.0`).
- **Known gap:** European qualifying rounds (August) aren't in the lists. Say so in the docs.

- **Birth dates:** `players.birth_date` comes from FPL, so it's missing for everyone who left the
  league before this season. `/players?compSeasons={s}&altIds=true&type=player&id=-1&page={p}&pageSize=100`
  (Premier League season ids: `pl_official.comp_seasons`) has them. Checked for 2024-25 and 2025-26:
  players who played but lack a birth date go from 238 to 15 and from 136 to 4 (appearances: 285 of
  11,566 and 65 of 11,492 still without). All 489 dates known on both sides agree. `pageSize=1000`
  times out (504); the list ends at the first empty page, before `numPages` says it does.

**Why both playing and not playing matter:** 90 minutes on Wednesday can mean tired, or still first
choice; being left out can mean saved for Saturday, injured, or out of favour. This task stores the
facts and takes no side.

## Design (decided)
**Tables** (`db.py`: SCHEMA and `FACT_TABLES`; upserted):
- `cup_fixtures`: `pl_fixture_id` INTEGER PK, `season`, `competition` (the codes above),
  `kickoff_utc` TEXT (same format as `fixtures.kickoff_utc`, from `kickoff.millis`, which is UTC),
  `home_pl_team_id`, `away_pl_team_id`, `home_name`, `away_name`, `status`, `extra_time`.
  Only matches with at least one of that season's Premier League clubs. Names are kept because
  opponents like PSG aren't in `teams`.
- `cup_player_match`: PK (`pl_fixture_id`, `opta_code`), `pl_team_id`, `started` 0/1, `came_on` 0/1,
  `minutes`. One row per player in the **matchday squad of a Premier League club** (both sides if
  both are). An unused substitute is 0/0/0; someone not in the squad has no row: that difference
  doesn't exist in FPL's data. Opponents' players are not stored.
- Players missing from `players` are stored here anyway, but never added to `players`.

- **`players.birth_date`**: filled **only where it is NULL**, for players already in `players`, as
  "YYYY-MM-DD" from `birth.date.millis` (UTC; can be negative for a birth before 1970). FPL's value
  is never overwritten. Sources: the player list above, then the line-ups (they carry `birth` too).

**Minutes rule** (tested on 28 line-ups: each side sums to exactly 11 × 90, or 11 × 120 with extra
time). Starters run from 0, substitutes from their `ON` event, until their `OFF` event or full time
(90, or 120 if `extraTime`). An event's minute is `clock.secs // 60`, capped at the end of its
`phase`: `1` 45, `2` 90, `X1` 105, `X2` 120 (stoppage time runs past it: 45+7 is 3,120 s, while the
second half restarts at 2,700). A substitute on at 90+ gets `came_on = 1`, `minutes = 0`: exact sums
are the check, and `came_on` says he played. A red card ends his minutes; no sample has one and
only the yellow code (`B`/`Y`) has been seen, so treat any other `B` description as a sending-off
and log it, to be checked against real data on the server.

**Fetching:** config in `config/sources.yaml` (`pl_official.cups`), code in a new
`sources/pl_official.py`, pure parsing in a new `transform/cups.py`.
- `real-fpl fetch-cups` (SERVER ONLY): the current season. 5 list requests, then one detail request
  for each finished match of our clubs that has no line-up stored yet.
  `--season 2024-25` (repeatable) for past seasons: the one-off backfill, about 8 minutes for all
  three at the configured 1 request/s. Resumable, because stored matches are skipped. With
  `--season` it also reads that season's player list (about 12 requests) for birth dates; the
  daily run doesn't need to, since FPL serves them for current players.
- `fetch-fpl --all` runs it last for the current season, so no new timer is needed. A failure warns,
  rolls back, and can't affect the FPL data already stored (the pattern around `ingest_fixtures`).
- A finished match whose line-up is missing or isn't 11 per club is skipped with a warning and tried
  again next run. One bad match never stops the rest.
- A list that is empty or shorter than its `numEntries` is an error for that competition: store
  nothing from it. Otherwise, unplayed rows of that competition and season that are no longer in
  the list are deleted (moved or cancelled); finished ones never are.
- Every response is archived first (`get_json`, invariant 2).

## Files to touch
- `config/sources.yaml`, `src/real_fpl/db.py`, `src/real_fpl/cli.py`
- `src/real_fpl/sources/pl_official.py` (new), `src/real_fpl/transform/cups.py` (new)
- `tests/conftest.py` (block the network in every test), `tests/test_cups.py` (new). Samples are committed in `tests/fixtures/pl_official/`: real
  responses, trimmed. Add hand-made variations in the test itself, not by fetching
- `docs/data-sources.md` (what we use it for, the gap), `docs/contracts.md` (the two tables),
  `README.md`, CLAUDE.md (`fetch-cups` under Commands, marked SERVER ONLY, and in "never run on
  the laptop"), `PLAN.md` and this file (status lines)

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Minutes: both sides of all three sample matches sum to 990 or 1,320; hand-made cases for a
      red card, a substitute who is himself taken off, on at 90+, and a first-half stoppage-time sub
- [ ] Only Premier League clubs' players are stored; an unused substitute has a 0/0/0 row
- [ ] Re-running stores nothing twice and doesn't request a stored match again (count the requests)
- [ ] Tests for: empty or short list, missing line-up, one failing match, a vanished upcoming match,
      and a `fetch-cups` failure inside `--all` leaving the FPL data stored and exit code 0
- [ ] Birth dates: fills a NULL, never overwrites a value, never adds a player
- [ ] **Nothing is fetched on the laptop**
- [ ] After merge, on the server (planner and Erik): backfill all three seasons, then check that
      every stored side sums to 990 or 1,320 (or has a logged sending-off), has 11 starters, and
      that match counts per competition and season agree with the API. Report how many
      players with minutes still lack a birth date, per season

## Out of scope
- Features, the model, the UI (003b comes next). One warning for it: past data knows which cup
  rounds a club reached; two weeks before, nobody did. 003b must not use that
- Match statistics; Premier League matches from this API; other competitions
