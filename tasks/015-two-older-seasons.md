# 015: Load 2022-23 and 2023-24 (league, cups, birth dates)

Area: ingest   ·   Model tier: sonnet (planned with the main agent 2026-12-16)

## Goal
Store two more closed seasons, with the same data as 2024-25: league matches, European and cup
matches with minutes, and birth dates. **Loading them must not change any prediction**: whether to
train on them is 016's question.

## Context
**Why these two and not 2021-22:** FPL's own season totals (`player_season`, checked on the laptop
2026-12-16) have `starts` and xG from 2022-23 on (3,959 and 4,702 starts) and only zeros before.

**Sources**, both already in use: the vaastav mirror for league matches (approved for these two
seasons by Erik, 2026-12-16) and the Premier League's API for cups and birth dates (014).

**What differs in older files** (from memory, so step 0 checks it):
- `players_raw.csv` may have no `opta_code` column. Today every one of that season's players would
  then be dropped, and the run would still "succeed" with 0 match rows.
- The defensive stats aren't there: they stay NULL, as in 2024-25.
- 2022-23: the whole of GW7 was postponed, so 37 gameweeks with matches is probably right.

**Who gets the new rows without asking:** `build-features` covers every season in `player_gw`, and
`train` refits the live model on every row with a known result. Without a guard, the first rebuild
after the backfill would change the live predictions.

**Order:** merge this first, then backfill on the server. Never the other way round: older code has
no guard. The same goes for any worktree branched before this merge.

## Step 0: check the sources (server, Erik + planner, before any code)
Nothing is written to the database; the responses are archived as always. From the repo folder:

```bash
uv run python - <<'PY'
from real_fpl.config import load_config
from real_fpl.http import historical_fetcher, pl_fetcher
from real_fpl.transform.historical import read_csv
cfg = load_config()
h, pl = cfg["historical"], cfg["pl_official"]
f = historical_fetcher()
need = {
    "merged_gw": "element fixture round was_home opponent_team kickoff_time minutes starts total_points "
                 "bonus bps value xP expected_goals expected_assists expected_goal_involvements".split(),
    "players_raw": "id code opta_code element_type team web_name".split(),
    "fixtures": "id event kickoff_time team_h team_a finished pulse_id".split(),
    "teams": "id name pulse_id".split(),
}
for s in ("2022-23", "2023-24"):
    for name, cols in need.items():
        rows = read_csv(f.get_text(h["base_url"] + h["files"][name].format(season=s), label=f"{s}/{name}"))
        print(s, name, len(rows), "rows, missing:", [c for c in cols if c not in rows[0]] or "nothing")
p = pl_fetcher()
for comp in (1, 2, 3, 2247, 4, 5):
    url = pl["base_url"] + pl["endpoints"]["compseasons"].format(competition_id=comp)
    r = p.get_json(url, {"page": 0, "pageSize": 100}, label="compseasons")
    print(comp, [(x.get("label"), x.get("id")) for x in r.get("content", r.get("compSeasons", []))
                 if any(y in str(x.get("label")) for y in ("2022", "2023", "2024"))])
PY
```

**Result (run on the server 2026-12-16):** every needed column is there except `opta_code`, missing
in both seasons, so design point 2 is needed. Rows in `merged_gw`: 26,505 and 29,725. All six
2024-25 ids match the config. Competition season ids:

| | comp | 2022-23 | 2023-24 |
|---|---|---|---|
| Premier League | 1 | 489 | 578 |
| Champions League `UCL` | 2 | 499 | 589 |
| Europa League `UEL` | 3 | 520 | 676 |
| Conference League `UECL` | 2247 | 528 | 690 |
| FA Cup `FAC` | 4 | 540 | 700 |
| League Cup `EFL` | 5 | 505 | 587 |

## Design (decided)
1. **Config:** add both seasons to `historical.seasons`, `pl_official.comp_seasons` and every
   competition in `pl_official.cups`.
2. **Missing `opta_code`:** one helper in `transform/historical.py`, used by `element_to_opta`,
   `season_players_rows` and `past_players_rows`: the file's `opta_code` if it has one, otherwise
   `"p" + code`. This is an id, not a name match, so invariant 1 holds: `opta_code = 'p' || fpl_code`
   for all 1,258 stored players. No `code` either: skip the player, as today.
3. **Fail loudly:** `ingest_season` raises before writing anything if no match row could be mapped.
4. **The training guard:** `train.load` reads only the seasons in `SPLIT` (`model/evaluate.py`)
   unless the caller passes others: `load(conn, seasons=None)`. The filter goes in the SQL.
   `scripts/diagnose_p.py` uses `load` too, so it's covered.
   `model_rows` itself does get the new seasons: 016 and 004a need them there.
5. Nothing else changes: `fetch-historical` and `fetch-cups` already take `--season`.

## Files to touch
- `config/sources.yaml`
- `src/real_fpl/transform/historical.py`, `src/real_fpl/sources/historical.py`
- `src/real_fpl/model/train.py` (`load` only)
- `tests/test_historical.py`, `tests/test_model.py`
- `docs/data-sources.md` (seasons covered by both sources), `docs/modelling.md` (two lines: the new
  seasons are in `model_rows` but not trained on)
- This file

## Acceptance checks
Before merge (no fetching on the laptop):
- [x] `uv run pytest -q` passes
- [x] Tests: a file without `opta_code` gives the same ids as one with it; a blank `opta_code` with
      a `code` too; neither is skipped without a crash; a file where nothing maps raises and writes
      nothing
- [x] Test: with an extra older season in `model_rows`, `load` leaves it out, and returns it when asked
- [x] `uv run real-fpl train --no-write` gives the same report as `master`
      (checked by the planner on both branches, on features rebuilt in private temp tables)

After merge, on the server (Erik + planner):
- [x] Save the current numbers first: `train --no-write` output, and row counts per season
- [x] `uv run real-fpl fetch-historical --season 2022-23 --season 2023-24`. Always name the seasons:
      without `--season` it reloads the other two as well
- [x] `uv run real-fpl fetch-cups --season 2022-23 --season 2023-24` (second: it needs the clubs and
      players from the first). Roughly 5-6 minutes; safe to re-run

Then `scripts/pull-db.sh` and `build-features` on the laptop, and check:
- [x] 380 fixtures and 20 clubs per season; 0 unmapped rows; 38 gameweeks, or a named reason
- [ ] Every settled match has 11 starters per side (2023-24 yes, 2022-23 no: see below)
- [ ] **Totals agree with FPL's own:** minutes, points, starts and xG summed per player from
      `player_gw` against `player_season` (246 and 295 players). 2024-25 and 2025-26 agree for over
      99.7%; look into anything below 99%
- [x] Cups: 11 starters per stored side (10 where the API forgot one, 014a: list those), and
      minutes summing to 990 (1,320 with extra time), except for those sides, sendings-off and
      injuries with no substitute left. For comparison: 24 of 523 sides fell short in the first
      load. List finished matches still without a line-up
- [x] Players with minutes but no birth date, per season (9 in each of the last two)
- [x] `model_rows` for 2024-25 and later is identical to before, column by column
- [x] `train --no-write` gives the saved report again

**Results (2026-12-16).** 380 fixtures and 20 clubs per season; 2022-23 has 37 gameweeks (GW7 was
postponed). Minutes and points agree 100% in both seasons; starts and xG agree 100% in 2023-24 only.
**2022-23 has 0 for starts, xG and xGC in GW1-15, where they are really unknown**, so those two checks
fail for it. Left as it is and not used for training (`docs/modelling.md`); repairing it would be 015a.
Cups: 309 of 309 line-ups, all with 11 starters; 15 of 375 sides fell short on minutes (14 sendings-off,
1 without a substitute left). No birth date: 2 and 1 players who played. `model_rows` from 2024-25 on
and the train report are identical with and without the new seasons.

## Out of scope
- Training on the new seasons (016), last-season features (004a), midweek features (003b)
- 2021-22 and older
- The UI. It will show two more seasons on the Stats and player pages by itself; DC columns are
  empty there, as for 2024-25
