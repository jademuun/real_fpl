# Data contracts between worktrees

Moved out of CLAUDE.md on 2026-12-09. Changing a column is a change to both sides: update this file first, in the same PR.

## Contract: `predictions` (model writes, UI reads)

Agreed 2026-11-27 so the UI can be built against fake rows before the model exists. Changing a
column is a change to both sides: update this section first.

```sql
CREATE TABLE predictions (
    season          TEXT    NOT NULL,
    opta_code       TEXT    NOT NULL,   -- player; join to players / season_players
    decision_gw     INTEGER NOT NULL,   -- predicted as of just before this gameweek's deadline
    fpl_fixture_id  INTEGER NOT NULL,   -- the match; join to fixtures
    gameweek        INTEGER NOT NULL,   -- gameweek of that match
    horizon         INTEGER NOT NULL,   -- gameweek - decision_gw: 0, 1 or 2
    pred_points     REAL    NOT NULL,   -- expected FPL points, full precision
    pred_points_if_plays REAL,          -- expected points IF HE PLAYS (S of the two-part model);
                                        -- NULL for versions that don't have it. Full precision
    model_version   TEXT    NOT NULL,   -- e.g. 'baseline_last4', 'trees_v1'
    created_at      TEXT    NOT NULL,   -- ISO-8601 UTC
    PRIMARY KEY (season, opta_code, decision_gw, fpl_fixture_id, model_version)
);
```

Plus a view `predictions_gw` with one row per (season, opta_code, decision_gw, gameweek,
model_version): `pred_points` summed over that gameweek's matches and `n_fixtures`
(2 = double gameweek, **0 = blank gameweek with `pred_points` 0.0**). It also carries
`pred_points_if_plays`: the sum over that gameweek's matches (a double gameweek = "if he plays
both"), **NULL** for a blank gameweek or a version without it.

`pred_points_if_plays` (added by task 010, also filled for v3 by task 003b) is filled for
`two_part_v1`, `two_part_v1_avail` (S of the v1 model) and `two_part_v3`, `two_part_v3_avail`
(S without defensive-contribution points + expected DC points). Since task 003d the UI shows
`two_part_v3_avail` (the newest version: `train` writes it last) and reads S from the same version
(`IF_PLAYS_VERSION`, same season and `decision_gw`). The main points, "if he plays" and P all come
from that one model, so **expected points = chance of playing x points if he plays**: `pred_points`
= P x factor x S, with the injury flag's factor at most 1 (`model/availability.factor`), and sums
over a double gameweek keep that. **This holds while S is not negative.** v3's S is not clipped; it
is positive because the loss `train` chooses is Poisson, but `GRID` still offers squared error, and
clipping S would be a model change. The transfer advice's P is `pred_points / pred_points_if_plays`
of `two_part_v3_avail`. `trees_v3_avail` and v1 are still written, to compare and to switch back.
**The main points, "if he plays" and P must always move together**, because mixing models makes
the advice reward a player for being unlikely to play. To switch back to the v3 trees (003c), set
`SHOWN_VERSION` (`model/train.py`) to `TREES_V3_AVAIL` and run `train`; then the factor-of-each-other
statement no longer holds and the UI must say so again (the test tying the two constants must allow
it). To switch back to v1, set `SHOWN_VERSION` to `trees_v1_avail` and `IF_PLAYS_VERSION`
(`web/queries.py`) to `two_part_v1_avail`, then run `train`; the test fails if the two constants
are not of the allowed pairs.
v2 is no longer written; v2 rows already stored stay. Display to one decimal, "–" when NULL or
when the column doesn't exist yet (a database not rebuilt since). Label it "if he plays", never
"if fit".

Rules for readers:
- **Display** `pred_points` rounded to one decimal; never round stored values or sums.
- Several `model_version`s coexist (the baseline and each model, for comparison). Show one at a
  time; the "current" one is the latest `created_at`.
- The live predictions are the rows with the season's highest `decision_gw`.
- Until the model exists the table is absent: show "no predictions yet".

## Contract: entry (fetch writes, UI reads)

Agreed 2026-11-27 for the UI's "My team" page; approved by Jade. One FPL manager's team,
fetched from two public FPL endpoints (`/entry/{id}/history/`, `/entry/{id}/event/{gw}/picks/`)
as part of `fetch-fpl --snapshot`, **only when `REAL_FPL_ENTRY_ID` is set**. That is set on the
server only, in the snapshot service's environment; the id never goes into a committed file.
No manager names are stored.

- `entry_gw (season, entry_id, gameweek, points, total_points, overall_rank, bank, value,
  event_transfers, event_transfers_cost, points_on_bench, active_chip)`,
  PK (season, entry_id, gameweek). `bank`/`value` in tenths of a million; `points` after hits.
- `entry_picks (season, entry_id, gameweek, slot, fpl_element_id, opta_code, multiplier,
  is_captain, is_vice_captain)`, PK (season, entry_id, gameweek, slot). `slot` 1-11 = starting
  XI, 12-15 = bench in order; `multiplier` 0 benched, 2 captain, 3 triple captain.
  **`opta_code` is NULL** if the element had no `season_players` row; `fpl_element_id` is
  always kept, so the pick still shows.
- `entry_auto_subs (season, entry_id, gameweek, element_out, element_in, opta_out, opta_in)`,
  PK (season, entry_id, gameweek, element_out): FPL's `automatic_subs` from the same picks
  response. FPL fills it in only once the gameweek has finished, so a gameweek still being
  played has no rows. The `opta_*` columns are NULL when unmapped, as in `entry_picks`; readers
  join to `entry_picks` on `fpl_element_id` (same season and gameweek, so the id is stable).
  Added 2026-12-02; older gameweeks are filled by `real-fpl reparse-entry` from the raw archive.
- `entry_transfers (season, entry_id, event, time, element_in, element_in_cost, element_out,
  element_out_cost, opta_in, opta_out)`, PK (season, entry_id, time, element_in): every transfer
  this season from `/entry/{id}/transfers/`, costs in tenths of a million, `time` ISO-8601 UTC as
  FPL serves it. `opta_*` NULL when unmapped, as in `entry_picks`. Added 2026-12-13 (task 012a)
  so readers can compute selling prices: **purchase price** of a squad player = `element_in_cost`
  of his latest transfer in, skipping gameweeks whose `entry_gw.active_chip` is `'freehit'` (the
  squad reverts); a player with no transfer in was in the GW1 squad, so his price at season start.
  Selling price = paid + ⌊(now − paid) / 2⌋ if now > paid, else now. Transfers made since the
  last fetch appear at the next fetch; unlike picks they are visible before the deadline.
- Settled facts once a deadline passes, so upserted. Picks are public only after a deadline:
  transfers made since the last deadline appear only after the next one.
- Readers show the entry with the newest gameweek and need no id. Until the tables have rows:
  "no team yet".

## Contract: cup matches (fetch writes, model reads)

Added with task 014. European and cup matches of each season's Premier League clubs, from the
Premier League's own API. Filled by `fetch-cups` (the daily `fetch-fpl --all` runs it for the
current season). Facts about the schedule and who played; no goals, xG or cards.

- `cup_fixtures (pl_fixture_id, season, competition, kickoff_utc, home_pl_team_id,
  away_pl_team_id, home_name, away_name, status, extra_time)`, PK `pl_fixture_id`.
  `competition` is `UCL`, `UEL`, `UECL`, `FAC` or `EFL`. `*_pl_team_id` = `teams.pl_team_id`
  for our clubs; the opponent (PSG, a lower-league side) is only in the name. `status` is `C`
  finished, `U` upcoming, `L` live. `kickoff_utc` has the same format as `fixtures.kickoff_utc`.
  Only matches with at least one of that season's Premier League clubs. Upcoming matches that
  disappear from the API (moved, cancelled) are deleted; finished ones never are.
- `cup_player_match (pl_fixture_id, opta_code, pl_team_id, started, came_on, minutes)`,
  PK (`pl_fixture_id`, `opta_code`). One row per player in the matchday squad of one of our
  clubs, only for finished matches. An unused substitute has 0/0/0. **A player with no row was
  not in the squad**: nothing says whether he was injured or left out, so read it as "unknown".
  Opponents' players are not stored. `opta_code` may be missing from `players` (players who left
  the league).
- `minutes` counts to the end of the match: 90, or 120 after extra time. A substitute who came
  on in stoppage time at the end has `came_on = 1` and `minutes = 0`. Each side normally adds up
  to exactly 11 x 90 (11 x 120). Exceptions: a sending-off, a player who goes off injured with no
  substitute left, and a side for which the API forgot one starter.
- **That forgotten starter** (5 of 453 matches so far, mostly Liverpool's goalkeeper) has no row,
  although he played. Recognise such a side by `SUM(started) = 10`, and don't read a missing row
  there as "not in the squad".
- **Leakage warning for features:** for past seasons the table knows which cup rounds a club
  reached. Two weeks before a match, nobody knew that. Use only matches whose `kickoff_utc` is
  before the moment you predict from, and never "this club is still in the cup" as a fact.
- Until the tables have rows (or exist): "no cup data".


## Contract: `team_ratings` (model writes; the UI and the transfer advice read it)

Added with task 005. **Derived.** Rebuilt from scratch, in the same transaction as `model_rows`,
by `build-features`. Since task 005a it is **read by the UI and the transfer advice** (our own
fixture difficulty, `src/real_fpl/transform/difficulty.py`); the points models don't read it. The
maths is in `src/real_fpl/transform/ratings.py`.

```sql
CREATE TABLE team_ratings (
    season      TEXT    NOT NULL,
    t           INTEGER NOT NULL,   -- ratings as of the deadline of gameweek t: matches with gameweek < t
    team        INTEGER NOT NULL,   -- fpl_team_id of that season (like model_rows.team)
    pl_team_id  INTEGER,            -- the club across seasons (teams.pl_team_id)
    att         DOUBLE PRECISION NOT NULL,  -- > 1: creates more xG than average against the same defences
    def         DOUBLE PRECISION NOT NULL,  -- > 1: concedes more xG than average against the same attacks
    mu          DOUBLE PRECISION NOT NULL,  -- league mean xG per side at t
    home        DOUBLE PRECISION NOT NULL,  -- H: a home side expects H x, an away side 1/H x
    n_matches   INTEGER NOT NULL,           -- this club's matches before t in the fit
    PRIMARY KEY (season, t, team)
);
```

- Expected xG of a side: `mu x att(side) x def(opponent) x (H at home, else 1/H)`.
- Seasons from 2023-24 on (2022-23's xG is wrong and is never used).
- **Rows at t = 1 (005a):** every season that has fixtures and teams and a previous rated season
  gets rows at t = 1: its starting ratings (last season's final ratings, promoted clubs the
  relegated clubs' mean, each set divided by its geometric mean), with `mu` and `home` of last
  season's end and `n_matches` = 0. A cold-start season (2023-24) has none until it has a match.
  A club with no settled match yet at a later t also has a row, with `n_matches` = 0.
  Otherwise a missing (season, t, team) row means "no rating"; readers must handle it.
- **Which t a reader uses:** for a match in gameweek g, the newest t of that season with
  `t <= g` (the transfer advice for decision gameweek D also caps it at `t <= D`). Never a later t.
- Model code joins on `(season, t = decision_gw, team)`.
- Task 005 also tried the ratings as `model_rows` columns and removed them again (they did not
  help; docs/modelling.md). `model_rows` has no rating columns.


## Contract: `set_piece_orders` (ingest writes; the UI and `real-fpl transfers` read it)

Added with task 007. **Derived from the archived bootstrap-static responses**, so it is upserted
(not append-only) and can be refilled any time by `real-fpl reparse-set-pieces`. It is **not a
model input**: the order only exists point-in-time in our own saves, which have a gap this
season (task 007 spec). Display only; the transfer advice does not read it.

```sql
CREATE TABLE set_piece_orders (
    fetched_at       TEXT    NOT NULL,   -- raw_fetches.fetched_at of the bootstrap it came from
    season           TEXT    NOT NULL,
    gameweek         INTEGER,            -- players.current_gameweek(bootstrap); NULL if none
    opta_code        TEXT    NOT NULL,
    penalties_order  INTEGER,            -- 1 = first choice; NULL = FPL lists none
    corners_order    INTEGER,            -- corners_and_indirect_freekicks_order
    direct_fk_order  INTEGER,            -- direct_freekicks_order
    PRIMARY KEY (fetched_at, opta_code)
);
```

- **One row per element with an `opta_code` per fetch, roles or not.** A player with three NULLs
  had no role in that fetch; that is how a *lost* role is seen. A player with no row at a fetch
  is read as "no role" (new to the season).
- `fetched_at` is the `raw_fetches.fetched_at` of that bootstrap in **both** the live fetch and the
  reparse, so the two never duplicate. Never `now()`.
- A **role** is an order of 1 or 2 for one of the three kinds (3 and up is not shown).
- Fetches with a NULL `gameweek` are ignored by readers. This season's saved fetches skip
  gameweeks (GW4-10); readers work the gap out from the fetches and compare "recent" only across
  a reference at most 5 gameweeks older than the newest (`transform/set_pieces.py`).
- Until the table has rows (or exists): "no set-piece data": no badges, no error.
