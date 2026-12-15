"""European and cup matches from the Premier League's API (task 014). Pure functions.

Two payload shapes arrive here:
  - a competition's fixture list (every match of one competition and season), and
  - one match with its line-ups and events.
Nothing here touches the network or the database; sources/pl_official.py does that.

All numbers in this API arrive as floats (id 127740.0, millis 1.79e12), so every id
and every minute goes through to_int before it is used or compared.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from .coerce import to_int

log = logging.getLogger(__name__)

# An event's minute is clock.secs // 60, but stoppage time runs past the end of its phase
# (45+7 is 3,120 s = minute 52, while the second half restarts at 2,700 s). Capping at the
# phase end puts "45+7" at 45 and "90+6" at 90, which is what makes both sides of a match
# add up to exactly 11 x 90 (or 11 x 120). X1 and X2 are the two halves of extra time.
PHASE_END = {"1": 45, "2": 90, "X1": 105, "X2": 120}

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class BadList(ValueError):
    """A fixture list that can't be trusted (empty, or shorter than it says it is)."""


class BadLineup(ValueError):
    """A finished match whose line-up is missing or clearly incomplete for one of our clubs."""


def _utc(millis: Any) -> datetime | None:
    ms = to_int(millis)
    if ms is None:
        return None
    # timedelta rather than fromtimestamp: it also works for negative values (born before 1970).
    return _EPOCH + timedelta(milliseconds=ms)


def kickoff_utc(millis: Any) -> str | None:
    """Same text format as fixtures.kickoff_utc ("2026-08-21T17:30:00Z")."""
    d = _utc(millis)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ") if d else None


def birth_date(birth: Any) -> str | None:
    """'YYYY-MM-DD' from {"date": {"millis": ...}}, in UTC, or None when there is none."""
    d = _utc(((birth or {}).get("date") or {}).get("millis"))
    return d.date().isoformat() if d else None


# --- the fixture list -------------------------------------------------------

def check_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """The matches of a list response, or BadList.

    An empty or truncated list must store nothing: the caller deletes upcoming matches that
    are "no longer in the list", and a half-empty list would wipe real ones.
    """
    content = payload.get("content") or []
    n = to_int((payload.get("pageInfo") or {}).get("numEntries"))
    if not content:
        raise BadList("the list is empty")
    if n is not None and len(content) < n:
        raise BadList(f"the list has {len(content)} matches but says it has {n}")
    return content


def _team_id(side: dict[str, Any]) -> int | None:
    return to_int((side.get("team") or {}).get("id"))


def _team_name(side: dict[str, Any]) -> str | None:
    return (side.get("team") or {}).get("name")


def fixture_rows(
    content: list[dict[str, Any]], season: str, competition: str, club_ids: set[int]
) -> list[dict[str, Any]]:
    """cup_fixtures rows, only for matches with at least one of the season's Premier League clubs."""
    rows = []
    for m in content:
        sides = m.get("teams") or []
        fid = to_int(m.get("id"))
        if len(sides) != 2 or fid is None:
            continue
        home, away = _team_id(sides[0]), _team_id(sides[1])
        if home not in club_ids and away not in club_ids:
            continue
        rows.append({
            "pl_fixture_id": fid,
            "season": season,
            "competition": competition,
            "kickoff_utc": kickoff_utc((m.get("kickoff") or {}).get("millis")),
            "home_pl_team_id": home,
            "away_pl_team_id": away,
            "home_name": _team_name(sides[0]),
            "away_name": _team_name(sides[1]),
            "status": m.get("status"),
            "extra_time": 1 if m.get("extraTime") else 0,
        })
    return rows


# --- the player list --------------------------------------------------------

def player_list_births(payload: dict[str, Any]) -> dict[str, str]:
    """{opta_code: 'YYYY-MM-DD'} for the players in one page of the player list."""
    out = {}
    for p in payload.get("content") or []:
        opta = (p.get("altIds") or {}).get("opta")
        born = birth_date(p.get("birth"))
        if opta and born:
            out[opta] = born
    return out


# --- one match --------------------------------------------------------------

def _event_minute(event: dict[str, Any]) -> int | None:
    secs = to_int((event.get("clock") or {}).get("secs"))
    if secs is None:
        return None
    minute = secs // 60
    cap = PHASE_END.get(str(event.get("phase")))
    return min(minute, cap) if cap is not None else minute


def minutes_by_player(match: dict[str, Any]) -> dict[int, dict[str, int]]:
    """{pulse person id: {started, came_on, minutes}} for everyone in either squad.

    Starters run from minute 0, substitutes from their ON event, until their OFF event, a
    sending-off, or full time (90, or 120 if the match went to extra time). A substitute
    who comes on at 90+ has came_on = 1 and minutes = 0: the sums stay exact, and came_on
    still says he played.
    """
    full_time = 120 if match.get("extraTime") else 90
    on: dict[int, int] = {}
    off: dict[int, int] = {}
    sent_off: dict[int, int] = {}
    booked: set[int] = set()
    for e in match.get("events") or []:
        pid, minute = to_int(e.get("personId")), _event_minute(e)
        if pid is None or minute is None:
            continue  # e.g. a card with no person attached
        if e.get("type") == "S" and e.get("description") == "ON":
            on[pid] = minute
        elif e.get("type") == "S" and e.get("description") == "OFF":
            off[pid] = minute
        elif e.get("type") == "B" and e.get("description") == "Y" and pid not in booked:
            booked.add(pid)  # a first yellow: he plays on
        elif e.get("type") == "B":
            # Seen in real data: "YR" (second yellow) and "R" (straight red). Two plain "Y"
            # for one person, or a code we don't know, count as a sending-off too, but loudly.
            if e.get("description") not in ("YR", "R"):
                log.warning("match %s: card event %r for person %s treated as a sending-off at "
                            "minute %s", match.get("id"), e.get("description"), pid, minute)
            sent_off.setdefault(pid, minute)  # the first one counts, if it is reported twice

    out: dict[int, dict[str, int]] = {}
    for team in match.get("teamLists") or []:
        starters = {to_int(p.get("id")) for p in team.get("lineup") or []}
        for p in (team.get("lineup") or []) + (team.get("substitutes") or []):
            pid = to_int(p.get("id"))
            if pid in starters:
                start = 0
            elif pid in on:
                start = on[pid]
            else:
                out[pid] = {"started": 0, "came_on": 0, "minutes": 0}  # unused substitute
                continue
            end = min(off.get(pid, full_time), sent_off.get(pid, full_time), full_time)
            out[pid] = {"started": int(pid in starters), "came_on": int(pid not in starters),
                        "minutes": max(0, end - start)}
    return out


def match_rows(match: dict[str, Any], club_ids: set[int]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """(cup_player_match rows, {opta_code: birth date}) for the Premier League clubs in a finished match.

    Raises BadLineup when a club of ours has no line-up or an implausible one, so the caller
    can skip the match and try again next run instead of storing a half picture. One missing
    starter is let through with a warning: the API really does that (5 of 453 matches, four of
    them Liverpool without a goalkeeper), and refusing would lose everyone else in the match.
    Such a side is recognisable afterwards: its `started` adds up to 10.
    """
    fid = to_int(match.get("id"))
    mins = minutes_by_player(match)
    lists = {to_int(t.get("teamId")): t for t in match.get("teamLists") or []}
    rows: list[dict[str, Any]] = []
    births: dict[str, str] = {}
    for side in match.get("teams") or []:
        club = _team_id(side)
        if club not in club_ids:
            continue  # opponents' players are not stored
        team = lists.get(club)
        n = len((team or {}).get("lineup") or [])
        if n not in (10, 11):
            raise BadLineup(f"match {fid}: {n} starters listed for team {club}")
        if n == 10:
            log.warning("match %s: the API lists only 10 starters for team %s; stored without "
                        "the missing one", fid, club)
        for p in (team.get("lineup") or []) + (team.get("substitutes") or []):
            opta = (p.get("altIds") or {}).get("opta")
            pid = to_int(p.get("id"))
            if not opta:
                # Never seen in the samples. Without the join key (invariant 1) he can't be
                # stored, but say so: otherwise a side's minutes quietly stop adding up.
                log.warning("match %s: player %s of team %s has no opta code, not stored", fid, pid, club)
                continue
            rows.append({"pl_fixture_id": fid, "opta_code": opta, "pl_team_id": club, **mins[pid]})
            born = birth_date(p.get("birth"))
            if born:
                births[opta] = born
    return rows, births
