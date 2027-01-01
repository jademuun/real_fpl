# real_fpl

A data pipeline for Fantasy Premier League. It collects player data from public APIs every day
and stores it so a model can later suggest which players to buy and sell.

Status: ingestion is built and runs daily on a home server, with 2024-25 and 2025-26 backfilled.
Feature engineering (Phase 2) is in progress; the model (Phase 3) comes next. A read-only web UI
shows the data.

## What it does

- Pulls player, fixture and per-match data (xG, xA, minutes, cards, bonus, price) from the FPL API,
  and closed seasons from a mirror of FPL's own history.
- Takes a **daily snapshot** of price, ownership and injury state. The API only shows these
  *as of now*, so a day that isn't captured can never be recovered.
- Stores everything in Postgres and exports to CSV or Parquet for analysis.

It holds three seasons of per-match history (2024-25 onwards, about 64,000 player-match rows)
and around 670 players in the current season. The web UI's home page shows the live numbers.

```mermaid
flowchart LR
    T["systemd timers<br/>home server<br/>daily + weekly"] --> F
    S1["FPL API"] --> F["Fetcher<br/>rate-limited, retries"]
    F -- "1 archive" --> R[("Raw archive<br/>gzipped JSON")]
    F -- "2 parse" --> P["Parsers<br/>pure functions"]
    P --> D[("Postgres")]
    D --- A["players, fixtures, player_gw<br/>upserted on natural keys"]
    D --- B["player_snapshots<br/>append-only, trigger-enforced"]
    D --> E["CSV / Parquet export"]
    E -.-> M["Features and model<br/>in progress"]
    D -. "read-only copy" .-> L["Laptop: analysis<br/>and web UI"]
    classDef planned stroke-dasharray: 5 5
    class M planned
```

The archive step comes before parsing on purpose: the raw response is saved first, so a parser
bug is fixed by re-parsing, not re-fetching.

## Design decisions

The three that matter, and why:

1. **Join on `opta_code`, never on names.** 17 surnames in the player list are duplicated, so a
   name join silently produces wrong rows. Opta IDs are identical across both sources
   (checked on 656 of 656 players) and stable between seasons, unlike FPL's own ids.
2. **Archive raw responses before parsing.** Every API response is gzipped to disk first. A parser
   bug then costs a re-parse, not a re-fetch of data that has since changed.
3. **`player_snapshots` is append-only**, enforced by Postgres triggers that reject `UPDATE`,
   `DELETE` and `TRUNCATE`. Training on end-of-season prices to predict that season's points leaks the future
   into the features, so the history has to be kept as it was seen.

Other conventions: settled facts are upserted on natural keys, so every command is safe to re-run;
endpoints and rate limits live in `config/sources.yaml`; transforms are pure functions from JSON
to rows and are tested against committed samples, never the live API.

## Running it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
# Fetching is for the home server only (see below); on any other machine, pull a copy.
uv run real-fpl init-db                    # create the schema
uv run real-fpl fetch-fpl --snapshot       # one request: price + injury state now
uv run real-fpl fetch-fpl --all            # + fixtures + every player's match history (~6 min)
uv run real-fpl fetch-historical           # one-off: 2024-25, 2025-26 from the FPL mirror
uv run real-fpl build-features             # rebuild the model's derived tables (~7 s)
uv run real-fpl train                      # compare models, write live predictions (~35 s)
uv run real-fpl fetch-cups                 # server: European and cup matches, who played (daily --all does it too)
uv run real-fpl fetch-cups --season 2024-25  # server, one-off per past season (~3 min each; repeatable)
uv run real-fpl reparse-entry              # server: re-store My team picks + auto subs from data/raw
uv run real-fpl export                     # CSV / Parquet out
uv run real-fpl status                     # row counts and last-fetch times
uv run real-fpl serve                      # web UI at http://localhost:8000
uv run pytest
```

## Daily run on a home server

A Debian machine at home is the only place that fetches. Two systemd user timers run the same
CLI:

| Timer | Command | When |
|---|---|---|
| `real-fpl-snapshot` | `fetch-fpl --snapshot` (bootstrap + fixtures) | every 4 h: 02, 06, 10, 14, 18, 22:00 (server time) |
| `real-fpl-full` | `fetch-fpl --all` | daily, 04:00 (was Mondays 08:30 until 2026-12-14) |

- With `REAL_FPL_ENTRY_ID` set (server only), the snapshot run also fetches that FPL team's
  gameweek history and any new gameweek's picks, about 2 requests a day.
- Every run also fetches the fixture list (one request), so results and the transfer
  deadlines (stored in `gameweeks`) are at most 4 hours old. Player stats still arrive only
  with the daily full fetch, so a match counts as played ("settled") only once it is finished
  *and* has player minutes; the live gameweek is the first whose deadline is still ahead.
- The daily full fetch ends with the European and cup matches of the current season
  (`fetch-cups`): the match list for five competitions, then one request for each finished
  match we have not stored yet. If that step fails it only prints a warning; the FPL data
  already stored is untouched and the next day's run picks up where it stopped.
- Snapshots are the time-sensitive part (see above); the full fetch only refreshes history
  that can always be re-downloaded. It runs daily because midweek gameweeks made a weekly run
  leave the model predicting with form one gameweek old (~6 min, ~650 polite requests).
- Timers use `Persistent=true`, so a run missed while the machine was off happens on next boot.
  A catch-up run records the state at that moment; it cannot recover the missed day.
- Single ingester by design: a second machine fetching would fork `player_snapshots`. Other
  machines pull a read-only copy instead of fetching:

  ```bash
  export REAL_FPL_REMOTE="server"   # an ssh host from ~/.ssh/config; once, e.g. in ~/.zshrc
  scripts/pull-db.sh
  ```

  It streams `pg_dump` over ssh (nothing listens on the network), restores it into a fresh
  database and only swaps it in when the restore succeeded, so a pull that fails halfway leaves
  the old copy usable. Both machines run the same `compose.yaml`; `scripts/create-db.sh <name>`
  makes a database and its own user on that instance.

## Backups

`scripts/backup-db.sh` runs on the server, nightly after the full fetch, and saves to a second
disk, because `player_snapshots` can never be fetched again:

```bash
REAL_FPL_BACKUP_DIR=/path/on/the/second/disk scripts/backup-db.sh
```

```
postgres/<db>/<db>-YYYY-MM-DD.dump         every database on the instance, the 30 newest of each
postgres/_globals/globals-YYYY-MM-DD.sql   users and password hashes, the 30 newest
real_fpl/raw/...                           the raw archive; files are added, never changed or removed
```

It refuses to run if the folder is on the main disk (an unmounted second disk, say), reads every
dump to the end before keeping it, and exits non-zero if anything failed.

To restore one database, load it into a new one, compare, then swap. Without `--create` a restore
doesn't bring back the database's owner or the revoked `CONNECT`, so both are set by hand:

```bash
# On an empty server only, and first: the users. "role postgres already exists" is expected,
# and the admin password becomes the one from the backup.
docker exec -i postgres psql -U postgres < globals-YYYY-MM-DD.sql

docker exec postgres psql -U postgres -c 'CREATE DATABASE fpl_restored OWNER fpl'
docker exec -i postgres pg_restore -U postgres --exit-on-error -d fpl_restored < fpl-YYYY-MM-DD.dump
docker exec postgres psql -U postgres -c 'REVOKE CONNECT ON DATABASE fpl_restored FROM PUBLIC'

# Compare it with what is there (row counts, latest snapshot). Then stop the timers, the web
# UI and the Kafka connector (its open connection blocks the rename; "Streaming to Kafka"), and
# swap (leave out the first rename if there is no old database):
curl -s -X PUT localhost:8083/connectors/fpl/stop
curl -s localhost:8083/connectors/fpl/status          # repeat until "STOPPED"
docker exec -i postgres psql -U postgres -v ON_ERROR_STOP=1 <<'SQL'
BEGIN;
ALTER DATABASE fpl RENAME TO fpl_broken;
ALTER DATABASE fpl_restored RENAME TO fpl;
COMMIT;
SQL
```

After the swap the stream needs two things:

1. Run `scripts/setup-stream.sh` again. The dump doesn't contain the grant to connect to the
   database, so Debezium's login would fail. When it asks for the password, give the one already in
   moflik's `.env`; a new one must be changed there too, followed by `docker compose up -d --wait`
   in moflik.
2. Do the [repair](#repair-a-lost-slot): the slot still belongs to the old database.

On an empty server, run the script after the restore and then send the connector. If Connect still
has the connector (its memory is in Kafka, not in Postgres), do the repair instead, without dropping
the slot: the new instance has none, and the old position means nothing to it.

The raw archive is restored by copying `real_fpl/raw/` back to `data/raw/`. The second disk is in
the same machine, so none of this covers losing the whole machine.

## Streaming to Kafka

Every row of `player_snapshots`, old and new, is also a message in the Kafka topic
`fpl.public.player_snapshots`. Kafka, Kafka Connect and Debezium run in a separate project, moflik.
Debezium first copies the whole table, then follows Postgres's write-ahead log (WAL), so a new row
arrives seconds after the fetch. Its bookmark in the WAL is a **replication slot**, `fpl_kafka`.

### Setting up

The connector commands run in this repo on the server; `localhost:8083` is Connect's REST API.

1. Restart Postgres with the new `compose.yaml`: copy it to `~/services/postgres` and run
   `docker compose up -d --wait` there.
2. `scripts/setup-stream.sh` makes the user and the publication, and asks for a new password
   (letters and digits).
3. In moflik's `.env`, add `FPL_DEBEZIUM_PASSWORD=` with that password.
4. In moflik's `compose.override.yaml`, add the network `postgres_default` to Connect (moflik's
   README, "Connect a project's database").
5. Restart Connect: `docker compose up -d --wait` in moflik.
6. Send the connector:

   ```bash
   curl -s -X PUT -H 'Content-Type: application/json' --data @streaming/player_snapshots.json \
       localhost:8083/connectors/fpl/config
   ```

### Checking

```bash
curl -s localhost:8083/connectors/fpl/status
docker exec postgres psql -U postgres -c "SELECT slot_name, active, wal_status,
    pg_size_pretty(pg_wal_lsn_diff(pg_current_wal_lsn(), confirmed_flush_lsn)) AS not_yet_read
    FROM pg_replication_slots"
```

The connector **and its task** must both say `RUNNING`: the connector can while the task has
`FAILED`. The slot should have `active` true and `wal_status` `reserved` or `extended`. `unreserved`
means the 5 GB limit is passed and the WAL is about to go; `lost` means it is gone.

### Repair a lost slot

A connector that was stopped past the limit can't continue, because Postgres has dropped the WAL it
hadn't read. The table is append-only, so nothing is lost: a new full copy repairs it.

```bash
curl -s -X PUT localhost:8083/connectors/fpl/stop
curl -s localhost:8083/connectors/fpl/status          # repeat until "STOPPED"
curl -s -X DELETE localhost:8083/connectors/fpl/offsets
docker exec postgres psql -U postgres -d fpl -c "SELECT pg_drop_replication_slot('fpl_kafka')"
curl -s -X PUT localhost:8083/connectors/fpl/resume
```

The whole table is copied again, so **readers see the old rows twice**; the key (`snapshot_ts`,
`opta_code`) tells which are the same.

### Stopping for good

A slot nobody reads holds back WAL up to the limit, so remove it too:

```bash
curl -s -X PUT localhost:8083/connectors/fpl/stop
curl -s localhost:8083/connectors/fpl/status          # repeat until "STOPPED"
curl -s -X DELETE localhost:8083/connectors/fpl/offsets
curl -s -X DELETE localhost:8083/connectors/fpl
docker exec postgres psql -U postgres -d fpl -c "SELECT pg_drop_replication_slot('fpl_kafka')"
```

## Data sources

Both are public JSON with no browser or HTML parsing needed:

- **FPL API** (`fantasy.premierleague.com/api`): the backbone.
- **Premier League API** (`footballapi.pulselive.com`): the official Opta feed. The source
  module is not built yet.
- **vaastav/Fantasy-Premier-League** on GitHub, for closed seasons only: FPL's own data scraped
  weekly into CSV, the only place per-match history survives once a season ends. Never used for
  the current season, and its end-of-season team strengths are never used as features (they
  would leak the future).

FBref, Understat, FotMob and WhoScored were checked and deliberately left out (bot protection,
client-rendered pages, or `robots.txt` disallowing it).

## Layout

```
config/sources.yaml     endpoints, season ids, rate limits
src/real_fpl/
  http.py               rate-limited session, retries, raw-response archiving
  db.py                 schema and upsert/append helpers
  sources/              one module per upstream source
  transform/            raw JSON -> table rows (pure functions)
  features/             derived tables for the model, rebuilt from the facts
  model/                baselines, trees, evaluation, the predictions table
  export.py             CSV / Parquet and the enriched player-match view
  web/                  the web UI: routes, SQL queries, HTML templates, CSS and JS
scripts/pull-db.sh      copy the server's database to this machine (see above)
scripts/backup-db.sh    nightly backup of every database and the raw archive (server)
scripts/setup-stream.sh the database user and publication for streaming to Kafka (server)
streaming/              the Kafka Connect connector settings
tests/                  run against committed samples in tests/fixtures/
data/                   database, raw archive, exports (gitignored, reproducible)
```

## Next

- Features for predicting each match in the next 3 gameweeks (in progress): history for 2024-25
  and 2025-26 is backfilled, and the target table (`target_rows`, one row per player per upcoming
  match per deadline) and the feature table (`model_rows`, 32 features measured as of each
  deadline, with a leakage test) are built. Next: baselines and the first model.
- Later: rest and rotation (needs European and cup fixtures), a date dimension.
- Model v1 (`real-fpl train`): gradient-boosted trees beat both simple baselines and FPL's own
  xP on a season-based split; live predictions go to the `predictions` table. FPL's injury flag
  is applied on top as a rule (`trees_v1_avail`; the UI now shows v3's two-part model, `two_part_v3_avail`: expected points = chance of playing × points if he plays; see `docs/modelling.md`): the next match is
  scaled by the chance of playing, and every match for players marked unavailable. Next: a two-part
  model (will he play × points if he plays), a fix for under-predicted defenders, and
  schedule-adjusted team ratings. Buy and sell suggestions come after that.

## Web UI

A small read-only website over the database:

- **Home**: headline numbers (a quick check that the daily fetch is alive), players in form,
  latest injury news.
- **Players**: filterable, sortable table plus a points-vs-price scatter of the same rows.
- **Player**: match-by-match history, points and price charts, any past season, with the club
  he played for *then*.
- **Predictions**: the model's expected points per player for the next three gameweeks, with a
  switch between model versions. Says "no predictions yet" until the model has run.
- **My team**: the tracked FPL squad on a pitch; each player's next 5 fixtures coloured by
  difficulty, with predicted points per match; and a row per player measuring him against his
  position (points vs price, minutes, finishing).
- **Stats**: three charts with the statistics explained (points vs price with a 95% band,
  minutes share vs points per 90, xGI vs actual G+A with a Poisson test), each with lists of
  who to look at: above the band, nailed and scoring vs part-timers to avoid, running hot vs
  due a return. Every listed player shows his next fixtures. Only listed players, or your own
  squad, are named on the charts; the rest are faded but still count in the fitted lines.
- **Best fixtures**: every club ranked by how easy its next 5 gameweeks are, and the players
  from the easiest clubs already scoring above the price baseline.
- **Fixtures**: difficulty grid for the next five gameweeks, double and blank gameweeks shown.
- **About**: this README, rendered.

Clubs are shown as small kit icons (`web/teams.py`), not crests: a single colour can't tell
the many red clubs apart, and crests are the clubs' trademarks.

```bash
uv run real-fpl serve                 # http://localhost:8000
uv run real-fpl serve --reload        # restart on code changes while developing
REAL_FPL_DSN='host=127.0.0.1 dbname=other user=fpl' uv run real-fpl serve   # another database
```

It is FastAPI rendering Jinja2 HTML templates, with htmx for in-place filtering and Chart.js for
the charts (both vendored in `src/real_fpl/web/static/`, so no Node and no CDN). The database is
a read-only Postgres session (the server refuses its writes), so the site cannot change it. It listens on 127.0.0.1 only and
has no login.
