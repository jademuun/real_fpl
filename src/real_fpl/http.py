"""Rate-limited HTTP client that archives every response before anything parses it.

The raw-first rule: a response is written to data/raw/ and recorded in the
raw_fetches table *before* it is handed back to a caller. Parsers then run
against disk. When a parser turns out to be wrong -- and with undocumented APIs
it will -- the fix is a re-parse, not a re-fetch of data that may have already
changed upstream.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import RAW_DIR, load_config

log = logging.getLogger(__name__)


class RateLimiter:
    """Minimum-interval limiter, shared across threads."""

    def __init__(self, per_sec: float) -> None:
        self._min_interval = 1.0 / per_sec if per_sec > 0 else 0.0
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            delta = time.monotonic() - self._last
            if delta < self._min_interval:
                time.sleep(self._min_interval - delta)
            self._last = time.monotonic()


class RetryableStatus(Exception):
    """A status worth retrying (429 or 5xx)."""


class Fetcher:
    """One per source. Owns the session, the rate limit and the raw archive."""

    def __init__(
        self,
        source: str,
        rate_limit_per_sec: float,
        headers: dict[str, str] | None = None,
        raw_dir: Path | None = None,
    ) -> None:
        self.source = source
        self.limiter = RateLimiter(rate_limit_per_sec)
        self.raw_dir = (raw_dir or RAW_DIR) / source
        self.session = requests.Session()
        cfg = load_config()
        self.session.headers.update({"User-Agent": cfg["user_agent"]})
        if headers:
            self.session.headers.update(headers)
        # Populated by callers so fetches can be recorded; left None in tests.
        self.conn = None
        self.last_fetched_at: str | None = None   # set by _record

    @retry(
        retry=retry_if_exception_type((RetryableStatus, requests.RequestException)),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _request(
        self,
        url: str,
        params: dict[str, Any] | None,
        method: str = "GET",
        json_body: Any = None,
    ) -> requests.Response:
        self.limiter.wait()
        resp = self.session.request(method, url, params=params, json=json_body, timeout=30)
        if resp.status_code == 429 or resp.status_code >= 500:
            # Honour Retry-After when the server sends one.
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    time.sleep(min(float(retry_after), 60))
                except ValueError:
                    pass
            raise RetryableStatus(f"{resp.status_code} for {url}")
        return resp

    def get_bytes(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        label: str,
        ext: str,
        archive: bool = True,
    ) -> bytes:
        """Fetch a body, archiving it first. Every typed getter goes through here.

        One path for all formats is what keeps the raw-first rule true: a new
        format (CSV today) can't grow its own fetch that forgets to archive.
        `label` names the subdirectory under data/raw/<source>/ and should
        identify the endpoint, not the specific resource, e.g. "element-summary".
        """
        resp = self._request(url, params)
        resp.raise_for_status()
        body = resp.content

        if archive:
            path = self._archive(label, body, ext)
            self._record(url, resp.status_code, body, path)

        return body

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        label: str,
        archive: bool = True,
    ) -> Any:
        """Fetch JSON, archiving the raw body first."""
        return json.loads(self.get_bytes(url, params, label=label, ext="json", archive=archive))

    def post_json(self, url: str, body: Any, *, label: str) -> Any:
        """POST a JSON body and return the parsed JSON reply, archiving both first.

        Same raw-first rule as the GETs, through the same `_archive`: the request
        body is saved as `<label>-request` *before* it is sent (so even a call
        that fails leaves a record of what we asked), and the reply is saved as
        `<label>` before it is parsed. Only bodies are archived, never headers:
        an API key travels in a header and must not end up on disk.

        An error reply (e.g. 400) is archived too, then raised as HTTPError;
        callers can read `exc.response` for the provider's message. No
        raw_fetches row is written (conn stays None): this is not source data.
        """
        self._archive(f"{label}-request", json.dumps(body, indent=2).encode(), "json")
        resp = self._request(url, None, "POST", body)
        reply = resp.content
        path = self._archive(label, reply, "json")
        self._record(url, resp.status_code, reply, path)
        resp.raise_for_status()
        return json.loads(reply)

    def get_text(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        label: str,
        ext: str = "csv",
        archive: bool = True,
    ) -> str:
        """Fetch text (e.g. CSV), archiving the raw body first."""
        body = self.get_bytes(url, params, label=label, ext=ext, archive=archive)
        # utf-8-sig drops a byte-order mark if a file has one; otherwise it is utf-8.
        return body.decode("utf-8-sig")

    def _archive(self, label: str, body: bytes, ext: str = "json") -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = self.raw_dir / label
        out_dir.mkdir(parents=True, exist_ok=True)
        # Include a content hash so repeat fetches within the same second do not
        # collide and identical payloads are obvious on disk.
        digest = hashlib.sha256(body).hexdigest()
        path = out_dir / f"{ts}-{digest[:12]}.{ext}.gz"
        with gzip.open(path, "wb") as fh:
            fh.write(body)
        return path

    def _record(self, url: str, status: int, body: bytes, path: Path) -> None:
        if self.conn is None:
            return
        from .config import PROJECT_ROOT

        # Kept so a caller can key derived rows on exactly this fetch (task 007), instead of
        # looking it up afterwards.
        fetched_at = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT INTO raw_fetches (url, source, fetched_at, http_status, sha256, path)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                url,
                self.source,
                fetched_at,
                status,
                hashlib.sha256(body).hexdigest(),
                str(path.relative_to(PROJECT_ROOT)),
            ),
        )
        self.conn.commit()
        self.last_fetched_at = fetched_at


def fpl_fetcher(conn=None) -> Fetcher:
    cfg = load_config()["fpl"]
    f = Fetcher("fpl", cfg["rate_limit_per_sec"])
    f.conn = conn
    return f


def pl_fetcher(conn=None) -> Fetcher:
    cfg = load_config()["pl_official"]
    # Sent because a 403-without-Origin was observed once (2026-09-11, see
    # CLAUDE.md). Re-tested live on 2026-09-12 and every configured endpoint
    # returned 200 with no headers at all -- so treat that 403 as unconfirmed,
    # not settled. Kept anyway: harmless if pulselive doesn't check it, and
    # cheap insurance if the check comes back.
    f = Fetcher("pl_official", cfg["rate_limit_per_sec"], headers={"Origin": cfg["origin"]})
    f.conn = conn
    return f


def historical_fetcher(conn=None) -> Fetcher:
    cfg = load_config()["historical"]
    f = Fetcher("historical", cfg["rate_limit_per_sec"])
    f.conn = conn
    return f
