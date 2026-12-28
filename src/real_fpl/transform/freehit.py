"""Free hit team, pure functions (no DB, no network).

A free hit lasts one gameweek and the squad then reverts, so each gameweek is its own
integer linear programme (ILP). Money is in tenths of a million. See tasks/012f-free-hit.md.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from . import transfers as t

# ASSUMED FPL's 2025-26 rule: one set of chips per half, the first half ends at the GW19
# deadline. Check against bootstrap `chips[].stop_event` later (out of scope for 012f).
FIRST_HALF_LAST_GW = 19

SQUAD_SHAPE = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
START_LIMITS = {"GKP": (1, 1), **t.LIMITS}


def solve(pool: dict[str, dict[str, Any]], budget: int, bench: dict[str, float],
          cap: dict[str, float] | None = None) -> dict[str, Any] | None:
    """Best 15 + XI + captain for one gameweek, or None if no legal team exists.

    pool[code] = {position, club, cost, pts, owned}; cost in tenths; club may be None (then
    he is left out of the club constraint). Binary variables per player: x (in the 15),
    s (starts), c (captain), f (the first outfield sub).
      squad:   sum x = 2 GKP, 5 DEF, 5 MID, 3 FWD;  sum x <= 3 per club;  sum cost x <= budget
      XI:      s <= x; sum s = 11; GKP 1, DEF 3-5, MID 2-5, FWD 1-3 starters
      captain: c <= s; sum c = 1
      first sub: f <= x - s; f = 0 for a keeper; sum f = 1
      maximise sum pts s + sum pts c + sum w_i pts (x - s - f) + w_first sum pts f
    with w_i = bench["gk"] for a keeper, bench["other_outfield"] for an outfielder and
    w_first = bench["first_sub"]. Linear stand-in for bench cover, which is not linear: the
    first outfield sub comes on about half the time, the others rarely. The reported value
    never uses these weights (see `value`).
    `cap` = {"owned_above": pct, "max_starters": n} makes it the differential: at most n
    starters with owned > owned_above (owned None counts as above), and such a player may be
    in the 15 only as a starter (x <= s), so the printed XI (chosen by points alone) cannot
    gain a high-owned player from the bench.
    Returns {squad, xi, captain, objective} (objective = the solver's, incl. the bench terms).
    """
    ids = list(pool)
    n = len(ids)
    if n == 0:
        return None
    X, S, C, F = 0, n, 2 * n, 3 * n
    rows: list[tuple[dict[int, float], float, float]] = []   # (coeffs, lo, hi)
    pos = {p: [i for i, c in enumerate(ids) if pool[c]["position"] == p] for p in t.POSITIONS}
    for p, k in SQUAD_SHAPE.items():
        rows.append(({X + i: 1 for i in pos[p]}, k, k))
    clubs: dict[Any, list[int]] = {}
    for i, c in enumerate(ids):
        if pool[c]["club"] is not None:
            clubs.setdefault(pool[c]["club"], []).append(i)
    for members in clubs.values():
        rows.append(({X + i: 1 for i in members}, 0, t.MAX_PER_CLUB))
    rows.append(({X + i: pool[c]["cost"] for i, c in enumerate(ids)}, 0, budget))
    rows.append(({S + i: 1 for i in range(n)}, 11, 11))
    for p, (lo, hi) in START_LIMITS.items():
        rows.append(({S + i: 1 for i in pos[p]}, lo, hi))
    rows.append(({C + i: 1 for i in range(n)}, 1, 1))
    rows.append(({F + i: 1 for i in range(n)}, 1, 1))
    for i in range(n):
        rows.append(({F + i: 1, X + i: -1, S + i: 1}, -np.inf, 0))   # f <= x - s
        rows.append(({S + i: 1, X + i: -1}, -np.inf, 0))     # s <= x
        rows.append(({C + i: 1, S + i: -1}, -np.inf, 0))     # c <= s
    if cap is not None:
        high = [i for i, c in enumerate(ids)
                if pool[c]["owned"] is None or pool[c]["owned"] > cap["owned_above"]]
        rows.append(({S + i: 1 for i in high}, 0, cap["max_starters"]))
        for i in high:
            rows.append(({X + i: 1, S + i: -1}, -np.inf, 0))  # x <= s

    A = lil_matrix((len(rows), 4 * n))
    lo = np.empty(len(rows))
    hi = np.empty(len(rows))
    for r, (coef, a, b) in enumerate(rows):
        for j, v in coef.items():
            A[r, j] = v
        lo[r], hi[r] = a, b
    pts = np.array([pool[c]["pts"] for c in ids])
    w = np.array([bench["gk"] if pool[c]["position"] == "GKP" else bench["other_outfield"]
                  for c in ids])
    # milp minimises, so negate. x: w*pts, s: (1-w)*pts, c: pts, f: (w_first - w)*pts.
    obj = -np.concatenate([w * pts, (1 - w) * pts, pts, (bench["first_sub"] - w) * pts])
    ub = np.ones(4 * n)
    ub[F + np.array(pos["GKP"], dtype=int)] = 0          # a keeper is never the first outfield sub
    res = milp(obj, constraints=LinearConstraint(A.tocsr(), lo, hi),
               integrality=np.ones(4 * n), bounds=Bounds(0, ub))
    if res.status != 0 or res.x is None:
        return None
    v = np.round(res.x).astype(int)
    pick = lambda off: [ids[i] for i in range(n) if v[off + i]]
    cap_id = pick(C)[0]
    return {"squad": pick(X), "xi": pick(S), "captain": cap_id, "objective": float(-res.fun)}


def value(codes: list[str], positions: dict[str, str], pts: dict[str, float],
          p_play: dict[str, float]) -> dict[str, Any]:
    """Reported value of 15 players in one gameweek: the same for every team compared.

      value = gw_value(...)["value"] + captain,   captain = highest pts in the best XI

    gw_value = best XI by points + bench cover with P(plays) (012c). The captain is added
    here (transfers leaves it out) because on a free hit he is part of what you buy; adding
    him to both sides keeps the comparison fair. Returns value, xi/bench ids (bench best
    first, as gw_value picks them) and the captain id.
    """
    players = [(positions[c], pts.get(c, 0.0), p_play.get(c, 1.0)) for c in codes]
    r = t.gw_value(players)
    xi = [codes[i] for i in r["members"]]
    captain = max(xi, key=lambda c: pts.get(c, 0.0))
    return {"value": r["value"] + pts.get(captain, 0.0), "xi_ids": xi,
            "bench_ids": [codes[i] for i in r["bench"]], "captain": captain,
            "cover": r["cover"]}


def chip_note(freehit_gws: set[int], gw: int) -> str:
    """'free hit available' or 'free hit already used this half' (information only).

    Assumes FPL's one-set-of-chips-per-half rule, first half ending at FIRST_HALF_LAST_GW.
    """
    half = lambda g: 1 if g <= FIRST_HALF_LAST_GW else 2
    if any(half(g) == half(gw) for g in freehit_gws):
        return "free hit already used this half"
    return "free hit available"
