"""Test database: one throwaway schema per test, inside a separate `fpl_test` database.

Why a schema per test: it is cheap to create and drop, gives every test a clean slate, and
the test schema is reached through `search_path` in the DSN, so the code under test needs no
special case. Why a separate database: so a test can never touch the real `fpl` data. The
fixture refuses any database whose name doesn't end in `_test`.

Postgres must be running (docker compose up -d, see compose.yaml). If it isn't, tests that
need it FAIL with one clear line rather than skip: skipped tests look like passing ones.
"""

from __future__ import annotations

import os
import uuid

import psycopg
import pytest
import requests
from psycopg import conninfo

TEST_DSN = os.environ.get("REAL_FPL_TEST_DSN") or "host=127.0.0.1 dbname=fpl_test user=fpl"


def _check_name(dsn: str) -> None:
    name = conninfo.conninfo_to_dict(dsn).get("dbname", "")
    if not name.endswith("_test"):
        pytest.exit(f"refusing to run tests against database {name!r}: its name must end in "
                    "'_test' (set REAL_FPL_TEST_DSN)", returncode=2)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test may reach the internet: only the server fetches (CLAUDE.md), and a test that
    forgot to fake a step would otherwise quietly call a live API. Every fetch in the project
    goes through requests.Session, so blocking it here covers all of them."""
    def blocked(self, method, url, *args, **kwargs):
        raise RuntimeError(f"a test tried to reach the network: {method} {url}")

    monkeypatch.setattr(requests.Session, "request", blocked)


@pytest.fixture
def dsn(monkeypatch):
    """A DSN whose search_path is a fresh, empty schema; dropped (with everything in it) after."""
    _check_name(TEST_DSN)
    real_connect = psycopg.connect
    try:
        admin = real_connect(TEST_DSN, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.fail("Postgres is not reachable: run `docker compose up -d` "
                    "(and see compose.yaml / scripts/create-db.sh for the fpl_test database)",
                    pytrace=False)
    schema = "t_" + uuid.uuid4().hex[:12]
    admin.execute(f'CREATE SCHEMA "{schema}"')

    # Close every connection the test opened before dropping the schema: an idle open
    # transaction would hold locks and make DROP SCHEMA wait.
    opened: list[psycopg.Connection] = []

    def tracking_connect(*args, **kwargs):
        c = real_connect(*args, **kwargs)
        opened.append(c)
        return c

    monkeypatch.setattr(psycopg, "connect", tracking_connect)
    yield f"{TEST_DSN} options='-c search_path={schema}'"
    monkeypatch.undo()
    for c in opened:
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass
    admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
    admin.close()
