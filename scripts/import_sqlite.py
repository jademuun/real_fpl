"""One-time import: copy a SQLite fpl.db into the (empty) Postgres database.

    uv run python scripts/import_sqlite.py path/to/fpl.db

This is the only place left that reads SQLite. It exists for the cutover, then it can go.

What it does, and why in this order:
  1. Opens the SQLite file read-only (the original is the fallback; it must never change).
  2. Creates the schema if needed, then REFUSES to run if any target table already has rows:
     importing twice would mix two histories, and player_snapshots can't be repaired.
  3. Copies every table in ALL_TABLES in ONE transaction, with COPY (fast, and all or nothing).
     Derived tables (target_rows, model_rows, predictions) are not copied: build-features and
     train rebuild them.
  4. Resets the raw_fetches identity sequence past the imported ids.
  5. Reads both sides back and compares EVERY row; exits non-zero on any difference.
     Only after the comparison does the import count as done, so a silent type or rounding
     change (REAL is 4 bytes in Postgres unless declared DOUBLE PRECISION) cannot slip through.

The target comes from REAL_FPL_DSN (default: the local `fpl` database).
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

from real_fpl import db


def pg_columns(conn, table: str) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = %s ORDER BY ordinal_position",
        (table,))]


def pg_key(conn, table: str) -> list[str]:
    return [r[0] for r in conn.execute(
        """
        SELECT a.attname FROM pg_index i
        JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY (i.indkey)
        WHERE i.indrelid = %s::regclass AND i.indisprimary
        ORDER BY array_position(i.indkey::int[], a.attnum::int)
        """, (table,))]


def main(path: str) -> int:
    src_path = Path(path)
    if not src_path.exists():
        print(f"no such file: {src_path}")
        return 2
    # mode=ro: SQLite itself refuses any write to the original.
    src = sqlite3.connect(f"{src_path.resolve().as_uri()}?mode=ro", uri=True)
    dst = db.connect()
    db.init_db(dst)

    nonempty = {t: n for t, n in db.table_counts(dst).items() if n > 0}
    if nonempty:
        print(f"refusing to import: target tables already have rows: {nonempty}")
        return 2

    sqlite_tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    plan: dict[str, list[str]] = {}
    for table in db.ALL_TABLES:
        if table not in sqlite_tables:
            print(f"note: {table} is not in the SQLite file; skipping")
            continue
        have = {r[1] for r in src.execute(f"PRAGMA table_info({table})")}
        cols = [c for c in pg_columns(dst, table) if c in have]
        missing = [c for c in pg_columns(dst, table) if c not in have]
        if missing:
            print(f"note: {table}: SQLite lacks {missing}; they stay NULL")
        plan[table] = cols

    # One transaction: either every table arrives or none does. The commit first matters:
    # the queries above left a transaction open, and inside one, transaction() is only a
    # savepoint, so nothing would ever be committed.
    dst.commit()
    with dst.transaction():
        for table, cols in plan.items():
            collist = ", ".join(cols)
            n = 0
            with dst.cursor() as cur, cur.copy(f"COPY {table} ({collist}) FROM STDIN") as cp:
                for row in src.execute(f"SELECT {collist} FROM {table}"):
                    cp.write_row(row)
                    n += 1
            print(f"copied {table}: {n:,} rows")
        # The ids came from SQLite, so the identity counter is still at 1: move it past them.
        dst.execute("SELECT setval(pg_get_serial_sequence('raw_fetches', 'id'), "
                    "COALESCE(MAX(id), 1), MAX(id) IS NOT NULL) FROM raw_fetches")
    dst.commit()

    # Verification: every row of every table, both directions, read back from the database
    # (a fresh connection, so it sees only what was really committed).
    dst.close()
    dst = db.connect()
    bad = 0
    total = 0
    worst_float = 0.0
    for table, cols in plan.items():
        key = pg_key(dst, table)
        ki = [cols.index(k) for k in key]
        collist = ", ".join(cols)
        a = {tuple(r[i] for i in ki): tuple(r) for r in src.execute(f"SELECT {collist} FROM {table}")}
        b = {tuple(r[i] for i in ki): tuple(r) for r in dst.execute(f"SELECT {collist} FROM {table}")}
        diffs = [k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]
        for k in diffs[:5]:
            print(f"  DIFF {table} {k}: sqlite={a.get(k)} postgres={b.get(k)}")
        for k in a.keys() & b.keys():
            for x, y in zip(a[k], b[k]):
                if isinstance(x, float) and isinstance(y, float):
                    worst_float = max(worst_float, abs(x - y))
        total += len(a)
        bad += len(diffs)
        print(f"{'OK  ' if not diffs else 'FAIL'} {table}: {len(a):,} rows sqlite, "
              f"{len(b):,} rows postgres, {len(diffs)} different")
    print(f"compared {total:,} rows, {bad} different, max float difference {worst_float}")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
