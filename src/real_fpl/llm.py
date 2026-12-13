"""Gemini client: reads the key and config, calls the API, archives the exchange.

Plain HTTP on purpose (no SDK) so the request and reply are visible as they are
on the wire. The pure parts live in `transform/llm.py`.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any

import requests

from .config import DB_PATH, load_config
from .http import Fetcher, RetryableStatus
from .transform import llm as t

KEY_HINT = (
    "GEMINI_API_KEY is not set. Create a key at https://aistudio.google.com/apikey "
    "and export it in your shell profile."
)


class LLMError(RuntimeError):
    """A failure with a message that is safe to print (never contains the key)."""


def make_fetcher() -> Fetcher:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise LLMError(KEY_HINT)
    cfg = load_config()["llm"]
    # The key goes in a header, not a ?key= query string: URLs get logged and
    # archived, headers are not (the archive stores bodies only). It is read
    # here, at call time, and lives only in this session's headers.
    return Fetcher("llm", cfg["rate_limit_per_sec"], headers={"x-goog-api-key": key})


def generate(prompt: str, schema: dict[str, Any] | None = None, fetcher: Fetcher | None = None) -> dict[str, Any]:
    """One generateContent call; returns the parsed reply."""
    cfg = load_config()["llm"]
    f = fetcher or make_fetcher()
    url = f"{cfg['base_url']}/models/{cfg['model']}:generateContent"
    try:
        return f.post_json(url, t.build_payload(prompt, schema), label="generate-content")
    except requests.HTTPError as exc:
        resp = exc.response
        msg = ""
        try:
            msg = resp.json()["error"]["message"]
        except Exception:
            msg = (resp.text or "")[:300]
        # Status + URL + Google's message; never the request headers.
        raise LLMError(f"HTTP {resp.status_code} from {url}: {msg}") from None
    except RetryableStatus as exc:
        # Raised by Fetcher._request once 429/5xx has outlasted its retries; its
        # text is "<status> for <url>", with no headers.
        if str(exc).startswith("429"):
            raise LLMError(
                f"HTTP 429 from {url}: free-tier rate limit hit. Wait a minute and try again."
            ) from None
        raise LLMError(f"{exc} (server error, retries exhausted)") from None
    except requests.RequestException as exc:
        raise LLMError(f"request to {url} failed: {type(exc).__name__}") from None


def top_predictions(db_path=None, limit: int = 5) -> list[dict[str, Any]] | None:
    """Top players by predicted points for the next gameweek, or None if no predictions.

    Read-only connection (as the UI does): this task must never write the DB.
    """
    from .web import queries

    path = (db_path or DB_PATH)
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    except sqlite3.OperationalError:
        return None
    conn.row_factory = sqlite3.Row
    try:
        season = load_config()["current_season"]
        try:
            pred = queries.live_predictions(conn, season)
            if pred is None:
                return None
            rows = conn.execute(
                """
                SELECT pg.opta_code, p.web_name AS name, t.short_name AS team,
                       COALESCE(sp.position, p.position) AS position,
                       s.now_cost / 10.0 AS price, pg.pred_points
                FROM predictions_gw pg
                JOIN players p ON p.opta_code = pg.opta_code
                LEFT JOIN season_players sp ON sp.opta_code = pg.opta_code AND sp.season = pg.season
                LEFT JOIN teams t ON t.season = pg.season
                                 AND t.fpl_team_id = COALESCE(sp.fpl_team_id, p.fpl_team_id)
                LEFT JOIN player_snapshots s ON s.opta_code = pg.opta_code AND s.season = pg.season
                     AND s.snapshot_ts = (SELECT MAX(snapshot_ts) FROM player_snapshots WHERE season = pg.season)
                WHERE pg.season = ? AND pg.decision_gw = ? AND pg.gameweek = ? AND pg.model_version = ?
                ORDER BY pg.pred_points DESC LIMIT ?
                """,
                (season, pred["decision_gw"], pred["decision_gw"], pred["model_version"], limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return None  # table missing or locked: data is refreshing
        out = [dict(r) for r in rows]
        for r in out:
            r["pred_points"] = round(r["pred_points"], 2)
        return out or None
    finally:
        conn.close()
