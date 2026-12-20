"""Our own fixture difficulty, 1 (easiest) to 10 (hardest), from `team_ratings` (task 005a).

Pure functions: no network, no database. One number for attackers and one for defenders, both
about the OPPONENT and the VENUE only (the player's own club does not count):

    "An average club" has ratings of 1, so its own rating drops out. Playing opponent o with
    ratings (att_o, def_o) and the league level (mu, H), at the side's venue factor H_side
    (H at home, 1/H away):

        xg_for_avg     = mu x def_o x H_side     what an average club would create here
        xg_against_avg = mu x att_o / H_side     what an average club would concede here

    attack difficulty  = 9 - floor((xg_for_avg - 1.0) / 0.125), kept in 1..10
    defence difficulty = 2 + floor((xg_against_avg - 1.0) / 0.125), kept in 1..10

so attack is 1 from 2.0 xG up and 10 below 1.0 (the mirror image for defence). The steps are
fixed (not fitted), so the same number always means the same expected xG.

Which ratings: for a match in gameweek g, those of the newest deadline t of that season with
t <= g (an upcoming match uses the latest ratings, a past one what was known before it). The
transfer advice for decision gameweek D also caps t at D. A match without ratings has None
difficulties: we never fall back to FPL's own 1-5 number, which would mix two scales.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

STEP = 0.125            # xG per difficulty step
XG_BASE = 1.0           # the xG at which attack difficulty is 9 and defence difficulty is 2
ATTACK_AT_BASE = 9
DEFENCE_AT_BASE = 2
EASIEST, HARDEST = 1, 10

ATTACK, DEFENCE = "attack", "defence"
SIDES = (ATTACK, DEFENCE)
_SIDE_OF_POSITION = {"FWD": ATTACK, "MID": ATTACK, "DEF": DEFENCE, "GKP": DEFENCE}


def _clamp(x: int) -> int:
    return max(EASIEST, min(HARDEST, x))


def attack_difficulty(xg_for_avg: float) -> int:
    """How hard it is to create chances: low where an average club would create a lot."""
    return _clamp(ATTACK_AT_BASE - math.floor((xg_for_avg - XG_BASE) / STEP))


def defence_difficulty(xg_against_avg: float) -> int:
    """How hard it is to keep a clean sheet: high where an average club would concede a lot."""
    return _clamp(DEFENCE_AT_BASE + math.floor((xg_against_avg - XG_BASE) / STEP))


def side_for(position: str | None) -> str:
    """FWD and MID are judged by attack difficulty, DEF and GKP by defence difficulty."""
    return _SIDE_OF_POSITION.get(position or "", ATTACK)


def choose_t(available: Iterable[int], gameweek: int, cap: int | None = None) -> int | None:
    """The newest t with t <= gameweek (and <= cap, if given), or None."""
    limit = gameweek if cap is None else min(gameweek, cap)
    ok = [t for t in available if t <= limit]
    return max(ok) if ok else None


def venue_factor(home: float, is_home: bool) -> float:
    return home if is_home else 1.0 / home


NO_RATING: dict[str, Any] = {"attack": None, "defence": None, "xg_for": None, "xg_against": None,
                             "xg_for_avg": None, "xg_against_avg": None}


class Ratings:
    """One season's `team_ratings` rows, with the lookups above.

    rows: dicts with t, team, att, def, mu, home. An empty Ratings (the table is missing or has no
    rows) answers "no rating" for everything.
    """

    def __init__(self, rows: Iterable[dict[str, Any]] = ()):
        self._by_t: dict[int, dict[int, dict[str, Any]]] = {}
        for r in rows:
            self._by_t.setdefault(int(r["t"]), {})[int(r["team"])] = r

    def __bool__(self) -> bool:
        return bool(self._by_t)

    def has_t(self, t: int) -> bool:
        return t in self._by_t

    def fixture(self, gameweek: int, club: int, opp: int, is_home: bool,
                cap: int | None = None) -> dict[str, Any]:
        """attack / defence difficulty of `club` playing `opp`, plus the forecast for these two
        clubs (xg_for, xg_against; only for the tooltip). All None without the opponent's rating;
        only the forecast is None without the club's own. The ratings are those of the newest t
        <= gameweek (and <= cap)."""
        t = choose_t(self._by_t, gameweek, cap)
        return dict(NO_RATING) if t is None else self.fixture_at(t, club, opp, is_home)

    def fixture_at(self, t: int, club: int, opp: int, is_home: bool) -> dict[str, Any]:
        """Like `fixture`, with the ratings of exactly this t (the check script uses it)."""
        rows = self._by_t.get(t)
        o = rows.get(opp) if rows else None
        if o is None:
            return dict(NO_RATING)
        h = venue_factor(o["home"], is_home)
        xg_for_avg = o["mu"] * o["def"] * h
        xg_against_avg = o["mu"] * o["att"] / h
        me = rows.get(club)
        return {
            "attack": attack_difficulty(xg_for_avg),
            "defence": defence_difficulty(xg_against_avg),
            "xg_for": xg_for_avg * me["att"] if me else None,
            "xg_against": xg_against_avg * me["def"] if me else None,
            # what an average club would create / concede here: the unrounded numbers
            "xg_for_avg": xg_for_avg, "xg_against_avg": xg_against_avg,
        }
