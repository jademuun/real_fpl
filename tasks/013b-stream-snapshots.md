# 013b: Send player snapshots to Kafka

Area: ingest   ·   Model tier: sonnet

## Goal
Every row of `player_snapshots`, old and new, is also a message in the Kafka topic
`fpl.public.player_snapshots`. It is the first real stream, and the input for the first Flink job.

## Context
- Kafka, Connect and Debezium run in the separate project moflik. Its task 002b must be merged first: it
  lets Connect join this database's network and keeps passwords out of connector settings.
- Debezium reads Postgres's write-ahead log (WAL). Its bookmark, a **replication slot**, makes Postgres
  keep all WAL that Debezium hasn't read. Without a limit, a stopped Connect would fill the disk and
  stop Postgres.
- Decided with the human (2027-01-01): this table first, with its full history, and a 5 GB limit. The
  instance writes about 64 MB of WAL a day, so that is two to three months.
- The table is append-only, so a broken stream loses nothing: it is repaired with a new full copy.
- "(tested)" means tried on the laptop on 2027-01-01, in throwaway containers with a copy of the real data.

## Files to touch
- `compose.yaml`, `scripts/setup-stream.sh` (new), `streaming/player_snapshots.json` (new),
  `scripts/pull-db.sh`, `README.md`

## Design

### `compose.yaml`
`command: postgres -c wal_level=logical -c max_slot_wal_keep_size=5GB`, with comments on why. Settings
given this way win over `ALTER SYSTEM` (tested), so changing the limit later means editing this file and
a short restart. Both machines keep running the same file; the laptop has no slot, so the limit does
nothing there.

Also give the service a second name on its network, `networks: default: aliases: [shared-postgres]`. Connect
is on several networks, and moflik's demo database answers to the name `postgres` too, so with the plain
name the connector could reach the wrong database.

### `scripts/setup-stream.sh`
In the style of `create-db.sh`: run as `postgres` through `docker exec -i`, container from
`REAL_FPL_PG_CONTAINER`, password asked for twice and sent on stdin, safe to run again. Accept only
letters and digits in the password, because it also goes into moflik's `.env`. It stops with a clear
message if `wal_level` isn't `logical`. In database `fpl`, it:
1. creates the user `fpl_debezium` if missing, and sets `LOGIN REPLICATION NOSUPERUSER NOCREATEDB
   NOCREATEROLE` and the password. Users belong to the whole instance, hence the prefix.
2. grants it `CONNECT` on `fpl` and `SELECT` on `player_snapshots`, and nothing else
3. creates, if missing, the publication `fpl_kafka` for `player_snapshots` with `publish = 'insert'`,
   owned by `fpl` (`SET ROLE fpl`). Made here because `fpl_debezium` may not create one.

### `streaming/player_snapshots.json`
Sent with `PUT /connectors/fpl/config`:

```json
{
  "connector.class": "io.debezium.connector.postgresql.PostgresConnector",
  "tasks.max": "1",
  "plugin.name": "pgoutput",
  "database.hostname": "shared-postgres",
  "database.port": "5432",
  "database.user": "fpl_debezium",
  "database.password": "${env:FPL_DEBEZIUM_PASSWORD}",
  "database.dbname": "fpl",
  "topic.prefix": "fpl",
  "table.include.list": "public.player_snapshots",
  "slot.name": "fpl_kafka",
  "publication.name": "fpl_kafka",
  "publication.autocreate.mode": "disabled",
  "topic.creation.default.replication.factor": "1",
  "topic.creation.default.partitions": "1",
  "topic.creation.default.compression.type": "zstd"
}
```

Compression matters: moflik deletes a topic's oldest messages past about 1 GB. Uncompressed, the history
takes 190 MB and each day adds about 6 MB; compressed, the history takes about 21 MB (tested).

### `scripts/pull-db.sh`
Add `--no-acl --no-publications` to its `pg_restore`. Otherwise every pull fails once the server has the
new user, with `role "fpl_debezium" does not exist`, because the dump contains the grant (tested). The
laptop needs neither. `backup-db.sh` stays as it is: its dumps should contain both, and the users file
holds the user.

### `README.md`: a section "Streaming to Kafka", after "Backups"
1. What is streamed and where, and the setup order: restart Postgres with the new `compose.yaml`, run the
   script, put the password in moflik's `.env` as `FPL_DEBEZIUM_PASSWORD`, add the network
   `postgres_default` to moflik's `compose.override.yaml`, restart Connect, send the connector.
2. How to check: connector **and task** `RUNNING`; the slot's `active` and `wal_status` in
   `pg_replication_slots`.
3. **Repair**, when the slot is `lost` (tested), with the calls and the SQL written out: `PUT .../stop`,
   wait for `STOPPED`, `DELETE .../offsets`, `pg_drop_replication_slot('fpl_kafka')`, `PUT .../resume`.
   The whole table is copied again, so **readers see the old rows twice**; the key (`snapshot_ts`,
   `opta_code`) tells which are the same.
4. **Stopping for good:** the same stop and offsets calls, `DELETE /connectors/fpl`, then drop the slot.
   A slot nobody reads holds back WAL up to the limit.
5. In "Backups": stop the connector before swapping in a restored database, because an open connection
   blocks the rename. After the swap, run `setup-stream.sh` again: the dump doesn't contain the grant to
   connect to the database, so the login would fail. Then do the repair: the slot still belongs to the
   old database. When the script asks for the password, give the one already in moflik's `.env`; a new one
   must be changed there too, followed by `docker compose up -d --wait` in moflik. The script's last
   message says the same.
   On an empty server, run the script after the restore and then send the connector. If Connect still
   has the connector (its memory is in Kafka, not in Postgres), do the repair instead, without dropping
   the slot: the new instance has none, and the old position means nothing to it.

## Acceptance checks
Never touch the container `postgres`, its network or its databases, except to dump `fpl` from it and for
the test suite's use of `fpl_test`. Don't use moflik's containers, volumes or `.env`: run a throwaway Kafka
and Connect with `docker run`, under other names and host ports, on a throwaway network, with the images and
environment from moflik's `compose.yaml` and a made-up `FPL_DEBEZIUM_PASSWORD` passed with `-e`. Use a throwaway `postgres:17` container with the network alias
`shared-postgres`, started with the command from `compose.yaml` and filled from that dump. Remove everything you
created, by name.
- [ ] `uv run pytest -q` passes; `bash -n` is clean for both scripts; `docker compose config -q` passes
      with a dummy `POSTGRES_PASSWORD`
- [ ] `setup-stream.sh` works twice in a row; `fpl_debezium` can read `player_snapshots`, but can't read
      `players`, insert into `player_snapshots` or create a table
- [ ] With the connector file sent unchanged, the topic gets as many messages as the table has rows
- [ ] 695 rows inserted in one go give exactly 695 more messages, and updating `players` gives none
- [ ] After the README's repair steps the topic has grown by exactly the table's row count
- [ ] Following the README, a dump of the throwaway database is restored, swapped in and the stream repaired:
      the connector and its task are `RUNNING`, and the topic has grown by exactly the table's row count
- [ ] A dump of the throwaway database restores with `pull-db.sh`'s new options into an instance without
      the user `fpl_debezium`, and fails with the old ones

## Rollout (planner and human, on the server, not committed)
1. moflik 002b is running there. Start right after a fetch, with at least an hour to the next one.
2. Run the backup by hand. Copy `compose.yaml` to `~/services/postgres` and run `docker compose up -d
   --wait`: Postgres is away for some seconds. Check `wal_level`, the row counts and the web UI.
3. The human runs the script and fills in moflik's `.env`, so nobody else handles the password.
4. Send the connector and compare the counts. Compare again after the next fetch: that is the goal.
5. On the laptop, copy `compose.yaml` too, and run `pull-db.sh` once.

## Out of scope
- Other tables: they are rewritten in place, so most of their messages would repeat what was known
- Flink, and an alert when the connector fails or the slot falls behind
