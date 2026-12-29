"""Reading FPL's news text, and the yellow-card ban rule. Pure: no network, no DB.

FPL's `news` field is free text, but when it gives a date it always reads
`Suspended until 2 Jan` or `<reason> - Expected back 16 Jan` (counted on 2026-27, task 009).
Both the model (an injury rule) and the web (a badge) need that date, and the web never imports
`model/`, so the parsing lives here.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

_DATE = re.compile(r"(?:Suspended until|Expected back)\s+(\d{1,2})\s+([A-Z][a-z]{2})\b")
_MONTHS = {m: i for i, m in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}

MAX_AHEAD_DAYS = 183   # a date further ahead than this is not believed (see out_until)
STALE_DAYS = 60   # a text may name a date up to this long before it was seen (a stale text)


def as_utc(ts: Any) -> datetime:
    """A datetime, ISO text ('2026-12-28T19:33:13+00:00', '...Z') or pandas Timestamp as aware UTC."""
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    else:
        ts = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
    return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)


def out_until(news: str | None, seen_at: Any) -> datetime | None:
    """The date the news says he is out until, as the start of that day (UTC), else None.

    The text has no year. Take the year that puts the date nearest to `seen_at` (the snapshot's
    time, so it is point-in-time), allowing STALE_DAYS before it and anything after:
    '2 Jan' seen on 28 Dec is next year. A date more than MAX_AHEAD_DAYS after `seen_at` is a
    very stale text read as next year's (20 Oct seen on 28 Dec would zero him for the rest of the
    season): None, so today's rule applies.
    """
    if not isinstance(news, str) or seen_at is None:   # pandas hands a missing text over as NaN
        return None
    m = _DATE.search(news)
    if not m or m.group(2) not in _MONTHS:
        return None
    seen = as_utc(seen_at)
    best = None
    for year in (seen.year - 1, seen.year, seen.year + 1):
        try:
            d = datetime(year, _MONTHS[m.group(2)], int(m.group(1)), tzinfo=timezone.utc)
        except ValueError:      # 29 Feb in a common year
            continue
        if d < seen - timedelta(days=STALE_DAYS):
            continue
        if best is None or abs(d - seen) < abs(best - seen):
            best = d
    if best is not None and best - seen > timedelta(days=MAX_AHEAD_DAYS):
        return None
    return best


def parse_kickoff(text: str | None) -> datetime | None:
    """Kickoff text such as '2026-11-23T20:00:00Z' as aware UTC; None when missing."""
    return as_utc(text) if text else None


def missed_gameweeks(until: datetime, club_fixtures: Iterable[dict[str, Any]]) -> list[int]:
    """Gameweeks of his club's not-yet-played fixtures that kick off before `until`.

    `club_fixtures`: dicts with `gameweek` and `kickoff_utc`. A double gameweek counts once.
    """
    gws = set()
    for f in club_fixtures:
        k = parse_kickoff(f.get("kickoff_utc"))
        if k is not None and f.get("gameweek") is not None and k < until:
            gws.add(f["gameweek"])
    return sorted(gws)


def gw_text(gws: list[int]) -> str:
    """'GW19-20' for consecutive gameweeks, 'GW19, 21' otherwise, 'GW19' for one."""
    if not gws:
        return ""
    if len(gws) == 1:
        return f"GW{gws[0]}"
    if gws[-1] - gws[0] == len(gws) - 1:
        return f"GW{gws[0]}-{gws[-1]}"
    return "GW" + ", ".join(str(g) for g in gws)


def out_label(until: datetime, missed: list[int], short: bool = False) -> str:
    """'out until 16 Jan · misses GW19-20'; the short form (pitch cards) is the first part only."""
    base = f"out until {until.day} {until.strftime('%b')}"
    return base if short or not missed else f"{base} · misses {gw_text(missed)}"


# (cards that mean a ban, bans apply when the club has played fewer league matches than this)
_BANS = ((5, 19), (10, 32), (15, 38))


def yellow_risk(yellows: int, club_matches_played: int) -> tuple[int, int] | None:
    """(threshold, cutoff) of the ban he is one yellow card from, else None.

    Premier League rules (league matches only): 5 yellows within the club's first 19 league
    matches is a 1-match ban, 10 within the first 32 is 2 matches, 15 by the end is 3. So 4
    yellows is a risk only while the club has played fewer than 19, and 4 after that is no risk
    until 9. Counted by the club's matches played, not by gameweek.
    """
    for threshold, cutoff in _BANS:
        if yellows == threshold - 1 and club_matches_played < cutoff:
            return threshold, cutoff
    return None


def yellow_tip(yellows: int, risk: tuple[int, int]) -> str:
    threshold, cutoff = risk
    bans = {5: "one-match", 10: "two-match", 15: "three-match"}[threshold]
    ordinal = {5: "5th", 10: "10th", 15: "15th"}[threshold]
    when = {19: "before his club's 19th league match", 32: "before his club's 32nd league match",
            38: "by the end of the season"}[cutoff]
    return f"{yellows} yellow cards: a {ordinal} {when} means a {bans} ban"
