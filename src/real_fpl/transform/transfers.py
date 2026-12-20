"""Transfer search, pure functions (no DB, no network).

All money is in tenths of a million (FPL's own unit); convert only for display.

Why a best XI and not "player A vs player B": a transfer only matters if the new
player changes the team that would actually be fielded. A bench-only upgrade is
worth 0, and swapping a starter for a better bench player barely helps. So the
gain of a transfer is V(squad after) - V(squad before), where V picks the best
legal XI for each gameweek.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np

from . import difficulty

POSITIONS = ("GKP", "DEF", "MID", "FWD")
# Outfield formation limits: (min, max) per position; the XI has 1 GKP + 10 outfielders.
LIMITS = {"DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
HIT_COST = 4
MAX_PER_CLUB = 3


def selling_price(paid: int, now: int) -> int:
    """What FPL pays you when you sell.

    selling = paid + floor((now - paid) / 2) if now > paid, else now.

    FPL keeps half of any rise (rounded down to 0.1m), but passes on the whole of
    a fall. That is why the selling price differs from the current price.
    """
    if now > paid:
        return paid + (now - paid) // 2
    return now


def purchase_prices(
    squad: list[str],
    transfers: list[dict[str, Any]],
    freehit_gws: set[int],
    start_prices: dict[str, int],
) -> dict[str, int]:
    """Price paid per squad player.

    paid = element_in_cost of his latest transfer in (by `time`), ignoring free hit
    gameweeks; with no such transfer he was in the GW1 squad, so paid = start price
    (now_cost - cost_change_start). Free hit transfers are skipped because the squad
    reverts afterwards: those purchases never really happened.
    """
    latest: dict[str, tuple[str, int]] = {}
    for t in transfers:
        if t["event"] in freehit_gws or not t.get("opta_in"):
            continue
        cur = latest.get(t["opta_in"])
        if cur is None or t["time"] > cur[0]:
            latest[t["opta_in"]] = (t["time"], t["element_in_cost"])
    return {p: latest[p][1] if p in latest else start_prices[p] for p in squad}


def current_squad(
    picks: list[str],
    pick_gw: int,
    transfers: list[dict[str, Any]],
    freehit_gws: set[int],
) -> tuple[list[str], list[dict[str, Any]]]:
    """The squad now, and the transfers that were applied to get there.

    `picks` is the 15 opta_codes at `pick_gw` (the caller already stepped back one
    gameweek if that one was a free hit: the squad reverts after a free hit). Then
    every transfer with event > pick_gw is applied in time order, since transfers
    are visible before the deadline while picks are not. Transfers in free hit
    gameweeks are skipped (they are undone when the gameweek ends).
    """
    squad = list(picks)
    applied = sorted(
        (t for t in transfers if t["event"] > pick_gw and t["event"] not in freehit_gws),
        key=lambda t: t["time"],
    )
    for t in applied:
        if t.get("opta_out") not in squad:
            # Inconsistent data (e.g. a missed fetch): appending anyway would give 16 players.
            raise ValueError(
                f"transfer in GW{t['event']} sells {t.get('opta_out')}, who is not in the squad"
            )
        squad.remove(t["opta_out"])
        squad.append(t["opta_in"])
    if len(squad) != 15:
        raise ValueError(f"squad has {len(squad)} players after transfers, expected 15")
    return squad, applied


def bank_now(bank_at_pick_gw: int, applied: list[dict[str, Any]]) -> int:
    """bank = entry_gw.bank at the picks' gameweek + sum(out_cost - in_cost) of applied transfers."""
    return bank_at_pick_gw + sum(t["element_out_cost"] - t["element_in_cost"] for t in applied)


def best_xi(players: list[tuple[str, float]]) -> tuple[float, list[int]]:
    """Best legal XI from 15 (position, points) pairs: (sum, indices into `players`).

    Exactly 1 GKP and 10 outfielders with DEF 3-5, MID 2-5, FWD 1-3. For each legal
    (d, m, f) with d + m + f = 10 take the top d DEF, m MID, f FWD plus the top GKP;
    keep the best sum. Exact, and tiny (8 formations). The indices come back in XI
    order: GKP, then DEF, MID, FWD, each best first (ties keep input order).
    """
    by = {pos: sorted((i for i, (p, _) in enumerate(players) if p == pos),
                      key=lambda i: -players[i][1]) for pos in POSITIONS}
    if not by["GKP"]:
        return 0.0, []
    cum = {}
    for pos in LIMITS:
        c = [0.0]
        for i in by[pos]:
            c.append(c[-1] + players[i][1])
        cum[pos] = c
    best, pick = float("-inf"), (0, 0, 0)
    for d in range(LIMITS["DEF"][0], LIMITS["DEF"][1] + 1):
        for m in range(LIMITS["MID"][0], LIMITS["MID"][1] + 1):
            f = 10 - d - m
            if not LIMITS["FWD"][0] <= f <= LIMITS["FWD"][1]:
                continue
            if d >= len(cum["DEF"]) or m >= len(cum["MID"]) or f >= len(cum["FWD"]):
                continue  # not enough players of that position
            s = cum["DEF"][d] + cum["MID"][m] + cum["FWD"][f]
            if s > best:
                best, pick = s, (d, m, f)
    if best == float("-inf"):
        return 0.0, []
    d, m, f = pick
    members = by["GKP"][:1] + by["DEF"][:d] + by["MID"][:m] + by["FWD"][:f]
    return best + players[by["GKP"][0]][1], members


# --- P(plays) and bench cover -------------------------------------------------


def p_plays(pred_points: float | None, if_plays: float | None) -> float:
    """P(plays) = pred_points / pred_points_if_plays, clipped to [0, 1].

    Both numbers must come from the SAME model version (queries.IF_PLAYS_VERSION): the ratio is
    P(minutes > 0) x FPL's flag factor. No row, or if_plays <= 0 -> 1.0 (no cover; the
    caller counts these players). In a double gameweek both are sums over the fixtures,
    so this is the fixture-weighted average P: an accepted approximation.
    """
    if pred_points is None or if_plays is None or if_plays <= 0:
        return 1.0
    return min(1.0, max(0.0, pred_points / if_plays))


def _legal(counts: dict[str, int]) -> bool:
    return all(LIMITS[pos][0] <= counts[pos] <= LIMITS[pos][1] for pos in LIMITS)


_FILL_CACHE: dict[tuple, np.ndarray] = {}


def _fills(xi_pos: tuple[str, ...], bench_pos: tuple[str, ...],
           risky: tuple[int, ...]) -> np.ndarray:
    """0/1 matrix (2^|risky| x |bench|): row = subset A of `risky` (bit k of the mask =
    risky[k] misses), column = 1 if that bench player comes in, following FPL's auto-sub order.

    Missing starters are processed GKP first, then outfielders in XI order. Each takes
    the first unused bench player (bench order = best first) who keeps the XI legal:
    a GKP only for a GKP; for an outfielder the formation after the swap must stay
    DEF 3-5, MID 2-5, FWD 1-3. The other missing starters still count as present while
    checking (a simplification: we never look for a two-step reshuffle). A gap with
    no legal bench player stays empty. Depends only on positions, so it is cached.
    """
    key = (xi_pos, bench_pos, risky)
    hit = _FILL_CACHE.get(key)
    if hit is not None:
        return hit
    base = {pos: sum(1 for p in xi_pos if p == pos) for pos in LIMITS}
    out = []
    for mask in range(1 << len(risky)):
        missing = [risky[k] for k in range(len(risky)) if mask >> k & 1]
        missing.sort(key=lambda i: (xi_pos[i] != "GKP", i))  # GKP first, then XI order
        counts, used, came = dict(base), set(), []
        for m in missing:
            for b, bp in enumerate(bench_pos):
                if b in used:
                    continue
                if xi_pos[m] == "GKP" or bp == "GKP":
                    if xi_pos[m] == bp:
                        used.add(b); came.append(b)
                        break
                    continue
                after = dict(counts)
                after[xi_pos[m]] -= 1
                after[bp] += 1
                if _legal(after):
                    counts = after
                    used.add(b); came.append(b)
                    break
        row = np.zeros(len(bench_pos))
        row[came] = 1.0
        out.append(row)
    result = np.array(out).reshape(len(out), len(bench_pos))
    _FILL_CACHE[key] = result
    return result


def bench_cover(xi: list[tuple[str, float, float]],
                bench: list[tuple[str, float, float]]) -> dict[str, Any]:
    """Expected extra points from the bench in one gameweek, by scenarios.

    xi / bench are (position, pred_points, P); the bench is sorted best first.
    All 11 starters are enumerated (2^11 = 2048 scenarios, exact under independence): the
    model gives even certain starters P of about 0.95, so no starter is treated as certain.
    For every subset A of the starters ("these starters play 0 minutes"):

      prob(A) = prod_{s in A} (1 - P_s) x prod_{s not in A} P_s        (independence)
      gain_A  = sum of pred_points of the bench players who come in (see _fills)
      cover   = sum_A prob(A) x gain_A

    A bench player is used at most once per scenario, so two missing defenders and one
    bench defender give one gain, not two. A bench player's own pred_points already
    contains his own P; if he does not play either FPL moves on to the next bench
    player, which we ignore (small).
    """
    risky = tuple(range(len(xi)))
    fills = _fills(tuple(x[0] for x in xi), tuple(b[0] for b in bench), risky)
    # prob(mask) for all masks at once: each starter doubles the vector (bit k = misses).
    probs = np.ones(1)
    for i in risky:
        probs = np.concatenate([probs * xi[i][2], probs * (1 - xi[i][2])])
    cover = float(probs @ fills @ np.array([b[1] for b in bench]))
    total_prob = float(probs.sum())
    return {"cover": cover, "scenarios": fills.shape[0], "prob_sum": total_prob}


def gw_value(players: list[tuple[str, float, float]],
             cache: dict | None = None, ids: list[str] | None = None) -> dict[str, Any]:
    """One gameweek of a squad: best XI (by pred_points, as before), then bench cover.

    players = (position, pred_points, P) for the 15. Returns xi (sum), cover, value =
    xi + cover, and the XI / bench as indices into `players` (bench best first).
    `cache` (optional) keeps cover results keyed by the XI and bench ids, because a
    candidate swap usually leaves them unchanged.
    """
    total, members = best_xi([(p, pts) for p, pts, _ in players])
    inside = set(members)
    bench = sorted((i for i in range(len(players)) if i not in inside),
                   key=lambda i: -players[i][1])
    key = None
    if cache is not None and ids is not None:
        key = (tuple(ids[i] for i in members), tuple(ids[i] for i in bench))
        if key in cache:
            c = cache[key]
            return {"xi": total, "cover": c["cover"], "value": total + c["cover"],
                    "members": members, "bench": bench, "cover_info": c}
    c = bench_cover([players[i] for i in members], [players[i] for i in bench])
    if key is not None:
        cache[key] = c
    return {"xi": total, "cover": c["cover"], "value": total + c["cover"],
            "members": members, "bench": bench, "cover_info": c}


def squad_detail(
    squad: list[str], positions: dict[str, str], points: dict[str, list[float]],
    p_play: dict[str, list[float]] | None = None, caches: list[dict] | None = None,
) -> list[dict[str, Any]]:
    """Per gameweek of the window: gw_value() of the squad, with the member ids too.

    V(squad) = sum of `value` over the gameweeks = sum_g (best_xi_g + cover_g).
    A player missing from `points` counts as 0 points; missing from `p_play`, P = 1.
    """
    n = len(next(iter(points.values()))) if points else 3
    zero, one = [0.0] * n, [1.0] * n
    p_play = p_play or {}
    out = []
    for g in range(n):
        players = [(positions[p], points.get(p, zero)[g], p_play.get(p, one)[g]) for p in squad]
        r = gw_value(players, caches[g] if caches else None, squad)
        r["xi_ids"] = [squad[i] for i in r["members"]]
        r["bench_ids"] = [squad[i] for i in r["bench"]]
        out.append(r)
    return out


def squad_value(
    squad: list[str], positions: dict[str, str], points: dict[str, list[float]],
    p_play: dict[str, list[float]] | None = None, caches: list[dict] | None = None,
) -> list[float]:
    """xi + bench cover per gameweek (see squad_detail); without p_play cover is 0."""
    return [d["value"] for d in squad_detail(squad, positions, points, p_play, caches)]


def candidates(
    squad: list[str],
    pool: list[str],
    positions: dict[str, str],
    clubs: dict[str, Any],
    prices: dict[str, int],
    sell: dict[str, int],
    bank: int,
    points: dict[str, list[float]],
    free: int,
    p_play: dict[str, list[float]] | None = None,
) -> list[dict[str, Any]]:
    """Every legal single transfer, plus nothing else (the roll row is `roll()`).

    For each squad player OUT and each pool player IN of the same position: IN not in
    the squad; prices[IN] <= bank + sell[OUT]; no club above 3 players after the swap.
    gain = V(new) - V(current) with V = best XI + bench cover, per gameweek too;
    hit = 4 if free == 0 else 0; net = gain - hit; bank_after = bank + sell[OUT] - prices[IN].
    Sorted by net, best first.
    """
    caches: list[dict] = [{} for _ in range(len(next(iter(points.values()))) if points else 3)]
    base_det = squad_detail(squad, positions, points, p_play, caches)
    base = [d["value"] for d in base_det]
    base_xi = [d["xi"] for d in base_det]
    in_squad = set(squad)
    club_count = Counter(clubs[p] for p in squad)
    hit = HIT_COST if free == 0 else 0
    out: list[dict[str, Any]] = []
    for o in squad:
        funds = bank + sell[o]
        for i in pool:
            if i in in_squad or positions[i] != positions[o] or prices[i] > funds:
                continue
            after = club_count[clubs[i]] + (0 if clubs[i] == clubs[o] else 1)
            if after > MAX_PER_CLUB:
                continue
            new = [i if p == o else p for p in squad]
            det = squad_detail(new, positions, points, p_play, caches)
            per_gw = [d["value"] - b for d, b in zip(det, base)]
            gain = sum(per_gw)
            out.append({
                "out": o, "in": i, "price_in": prices[i], "sell_out": sell[o],
                "bank_after": funds - prices[i],
                "gain_gw": per_gw, "gain": gain, "hit": hit, "net": gain - hit,
                "gain_xi": sum(d["xi"] - b for d, b in zip(det, base_xi)),
            })
    out.sort(key=lambda r: r["net"], reverse=True)
    return out


# --- Factors for the advice (012d weighs them; code computes every number) ----

# Fixture outlook: gameweeks D+3 .. D+7 (the model already covers D..D+2), nearer ones weigh more.
OUTLOOK_WEIGHTS = (0.6, 0.45, 0.3, 0.2, 0.1)
OUTLOOK_FIRST = 3
TREND_TAIL = 0.05    # top / bottom 5 % of net transfers


def ease(difficulty: int) -> float:
    """ease = (10 - difficulty) / 7: our difficulty 3 -> 1.0, 10 -> 0.0 (task 005a)."""
    return (10 - difficulty) / 7


def club_outlooks(fixtures: list[dict[str, Any]], decision_gw: int,
                  ratings: difficulty.Ratings | None = None) -> dict[Any, dict[str, float | None]]:
    """outlook[club][side] = sum_{k=0..4} w_k x (sum of ease over the club's fixtures in GW D+3+k).

    D = decision_gw, w = (0.6, 0.45, 0.3, 0.2, 0.1); side is "attack" or "defence" (our
    difficulty, see transform/difficulty.py, from ratings capped at t <= D). A blank adds 0, a
    double gameweek adds two terms. A club with an unrated fixture in the range gets None for
    that side (a sum without it would be too low). A club with no fixture in the range is absent
    (callers: .get(club, {}).get(side, 0.0)).
    """
    ratings = ratings or difficulty.Ratings()
    weight = {decision_gw + OUTLOOK_FIRST + k: w for k, w in enumerate(OUTLOOK_WEIGHTS)}
    out: dict[Any, dict[str, float | None]] = {}
    for f in fixtures:
        w = weight.get(f["gameweek"])
        if w is None:
            continue
        for club, opp, at_home in ((f["team_h"], f["team_a"], True), (f["team_a"], f["team_h"], False)):
            d = ratings.fixture(f["gameweek"], club, opp, at_home, cap=decision_gw)
            sides = out.setdefault(club, {s: 0.0 for s in difficulty.SIDES})
            for s in difficulty.SIDES:
                if sides[s] is None:
                    continue
                sides[s] = None if d[s] is None else sides[s] + w * ease(d[s])
    return out


def trend_cutoffs(net_transfers: list[int]) -> tuple[float, float]:
    """(low, high): the net_transfers of the player at the bottom / top 5 % rank.

    k = ceil(0.05 n); high = k-th largest, low = k-th smallest. Rank-based, so no
    absolute threshold that would drift with the number of FPL managers.
    """
    import math
    vals = sorted(net_transfers)
    if not vals:
        return 0.0, 0.0
    k = max(1, math.ceil(TREND_TAIL * len(vals)))
    return vals[k - 1], vals[-k]


def trend(net: int | None, low: float, high: float) -> str:
    """'up' if net >= high (and > 0), 'down' if net <= low (and < 0), else 'flat'.

    The sign guard stops a tied block of zeros from counting as a trend.
    """
    if net is None:
        return "flat"
    if net > 0 and net >= high:
        return "up"
    if net < 0 and net <= low:
        return "down"
    return "flat"


def buy_rise_blocks(trend_in: str, bank_after: int) -> bool:
    """True if IN is trending up and bank_after < 1 (tenths): one 0.1m rise makes the move unaffordable."""
    return trend_in == "up" and bank_after < 1


def sell_drop_costs(trend_out: str, paid: int, now: int) -> bool:
    """True if trending down and selling_price(paid, now - 1) < selling_price(paid, now).

    Because of the half-rise rule a drop sometimes costs nothing (e.g. paid 50, now 51).
    """
    return trend_out == "down" and selling_price(paid, now - 1) < selling_price(paid, now)


# --- "May be rested" (012c-a): information only, never part of points, gain or order ---

# From five seasons of cup matches: regulars of this age who had just played a full cup match
# missed the next start (and were soon back) about 10 points more often than usual. The evidence
# is thin (190 cases, none of this season's 20), so it is a tie-breaker and not a prediction.
REST_AGE = 31
REST_CUP_MINUTES = 60
REST_MAX_GAP = timedelta(days=3.2)        # cup kickoff to league kickoff, strictly less
REGULAR_SHARE = 0.6                       # of his listed league matches this season
REGULAR_LAST = (2, 4)                     # and at least 2 starts in his last 4
CUP_AFTER_WINDOW = timedelta(days=4.5)
LOAD_WINDOW = timedelta(days=7)


def age_on(birth_date: str | None, when: datetime) -> int | None:
    """Whole years on that day; None if the birth date is missing or unreadable."""
    try:
        born = date.fromisoformat(birth_date or "")
    except ValueError:
        return None
    return when.year - born.year - ((when.month, when.day) < (born.month, born.day))


def is_regular(starts: list[int]) -> bool:
    """`starts` = 0/1 per listed, finished league match this season, oldest first."""
    need, last = REGULAR_LAST
    return (bool(starts) and sum(starts) >= REGULAR_SHARE * len(starts)
            and sum(starts[-last:]) >= need)


def may_be_rested(position: str | None, age: int | None, starts: list[int],
                  cup_minutes: int | None, cup_kickoff: datetime | None,
                  next_kickoff: datetime | None) -> bool:
    """The note. Anything unknown (None) means no note.

    cup_minutes / cup_kickoff: his club's latest finished cup match. next_kickoff: the club's
    first league match in the live gameweek, None in a blank.
    """
    if position is None or position == "GKP" or None in (age, cup_minutes, cup_kickoff, next_kickoff):
        return False
    return (age >= REST_AGE and cup_minutes >= REST_CUP_MINUTES and is_regular(starts)
            and timedelta(0) < next_kickoff - cup_kickoff < REST_MAX_GAP)


def last_finished_cup(matches: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The latest finished match (status C) among one club's cup matches."""
    return max((m for m in matches if m["status"] == "C"),
               key=lambda m: m["kickoff"], default=None)


def cup_after(matches: list[dict[str, Any]], next_kickoff: datetime | None) -> dict[str, Any] | None:
    """One club's first cup match in the 4.5 days after its next league match, if scheduled."""
    if next_kickoff is None:
        return None
    return min((m for m in matches
                if timedelta(0) < m["kickoff"] - next_kickoff <= CUP_AFTER_WINDOW),
               key=lambda m: m["kickoff"], default=None)


def roll(free: int) -> dict[str, Any]:
    """The 'do nothing' row: gain 0, no hit, and the free transfers next week = min(5, free + 1)."""
    return {"gain": 0.0, "hit": 0, "net": 0.0, "free_next_week": min(5, free + 1)}
