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
from typing import Any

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


def best_xi(players: list[tuple[str, float]]) -> float:
    """Best legal XI score from 15 (position, points) pairs.

    Exactly 1 GKP and 10 outfielders with DEF 3-5, MID 2-5, FWD 1-3. For each legal
    (d, m, f) with d + m + f = 10 take the top d DEF, m MID, f FWD plus the top GKP;
    keep the best sum. Exact, and tiny (8 formations).
    """
    by = {pos: sorted((pts for p, pts in players if p == pos), reverse=True) for pos in POSITIONS}
    if not by["GKP"]:
        return 0.0
    cum = {}
    for pos in LIMITS:
        c = [0.0]
        for v in by[pos]:
            c.append(c[-1] + v)
        cum[pos] = c
    best = float("-inf")
    for d in range(LIMITS["DEF"][0], LIMITS["DEF"][1] + 1):
        for m in range(LIMITS["MID"][0], LIMITS["MID"][1] + 1):
            f = 10 - d - m
            if not LIMITS["FWD"][0] <= f <= LIMITS["FWD"][1]:
                continue
            if d >= len(cum["DEF"]) or m >= len(cum["MID"]) or f >= len(cum["FWD"]):
                continue  # not enough players of that position
            best = max(best, cum["DEF"][d] + cum["MID"][m] + cum["FWD"][f])
    if best == float("-inf"):
        return 0.0
    return best + by["GKP"][0]


def squad_value(
    squad: list[str], positions: dict[str, str], points: dict[str, list[float]]
) -> list[float]:
    """Best XI per gameweek of the window (the XI may change each week, as in FPL).

    V(squad) = sum of this list. A player missing from `points` counts as 0.
    """
    n = len(next(iter(points.values()))) if points else 3
    zero = [0.0] * n
    return [
        best_xi([(positions[p], points.get(p, zero)[g]) for p in squad]) for g in range(n)
    ]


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
) -> list[dict[str, Any]]:
    """Every legal single transfer, plus nothing else (the roll row is `roll()`).

    For each squad player OUT and each pool player IN of the same position: IN not in
    the squad; prices[IN] <= bank + sell[OUT]; no club above 3 players after the swap.
    gain = V(new) - V(current), per gameweek too; hit = 4 if free == 0 else 0;
    net = gain - hit; bank_after = bank + sell[OUT] - prices[IN].
    Sorted by net, best first.
    """
    base = squad_value(squad, positions, points)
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
            per_gw = [a - b for a, b in zip(squad_value(new, positions, points), base)]
            gain = sum(per_gw)
            out.append({
                "out": o, "in": i, "price_in": prices[i], "sell_out": sell[o],
                "bank_after": funds - prices[i],
                "gain_gw": per_gw, "gain": gain, "hit": hit, "net": gain - hit,
            })
    out.sort(key=lambda r: r["net"], reverse=True)
    return out


def roll(free: int) -> dict[str, Any]:
    """The 'do nothing' row: gain 0, no hit, and the free transfers next week = min(5, free + 1)."""
    return {"gain": 0.0, "hit": 0, "net": 0.0, "free_next_week": min(5, free + 1)}
