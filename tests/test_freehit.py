"""Free hit ILP on a small made-up pool (no DB), checked against brute force."""

import itertools
import random

import pytest

from real_fpl.transform import freehit as fh
from real_fpl.transform import transfers as t

W = {"first_sub": 0.2, "other_outfield": 0.1, "gk": 0.05}


def make_pool(seed=0, shape=(3, 6, 6, 4), clubs=6):
    rnd = random.Random(seed)
    pool = {}
    for pos, n in zip(t.POSITIONS, shape):
        for k in range(n):
            pool[f"{pos}{k}"] = {"position": pos, "club": len(pool) % clubs,
                                 "cost": rnd.randrange(40, 80), "pts": round(rnd.uniform(0, 7), 2),
                                 "owned": rnd.choice([30.0, 60.0, None]) if rnd.random() < 0.25 else 3.0}
    return pool


def squad_best(sq, pool, cap=None, w=W):
    """Best solver objective of one 15: every legal XI, captain = top starter, first sub =
    the best-scoring outfield bench player (the weights make that the best choice).
    With `cap`: high-owned players must start and at most max_starters of them exist."""
    hi = set()
    if cap is not None:
        hi = {c for c in sq if pool[c]["owned"] is None or pool[c]["owned"] > cap["owned_above"]}
        if len(hi) > cap["max_starters"]:
            return None
    best = None
    for xi in itertools.combinations(sq, 11):
        n = {p: sum(1 for c in xi if pool[c]["position"] == p) for p in t.POSITIONS}
        if n["GKP"] != 1 or not all(t.LIMITS[p][0] <= n[p] <= t.LIMITS[p][1] for p in t.LIMITS):
            continue
        if any(c not in xi for c in hi):
            continue
        bench = [c for c in sq if c not in xi]
        outfield = [c for c in bench if pool[c]["position"] != "GKP"]
        first = max(outfield, key=lambda c: pool[c]["pts"])
        v = sum(pool[c]["pts"] for c in xi) + max(pool[c]["pts"] for c in xi)
        for c in bench:
            wt = w["first_sub"] if c == first else (
                w["gk"] if pool[c]["position"] == "GKP" else w["other_outfield"])
            v += wt * pool[c]["pts"]
        if best is None or v > best:
            best = v
    return best


def brute(pool, budget, cap=None):
    """Best solver objective over every legal 15."""
    by = {p: [c for c in pool if pool[c]["position"] == p] for p in t.POSITIONS}
    best = None
    for combo in itertools.product(*(itertools.combinations(by[p], fh.SQUAD_SHAPE[p])
                                     for p in t.POSITIONS)):
        sq = [c for part in combo for c in part]
        if sum(pool[c]["cost"] for c in sq) > budget:
            continue
        if max(sum(1 for c in sq if pool[c]["club"] == k) for k in {pool[c]["club"] for c in sq}) > 3:
            continue
        v = squad_best(sq, pool, cap)
        if v is not None and (best is None or v > best):
            best = v
    return best


def check_shape(pool, sol, budget):
    sq = sol["squad"]
    assert len(sq) == 15 == len(set(sq))
    for p, k in fh.SQUAD_SHAPE.items():
        assert sum(pool[c]["position"] == p for c in sq) == k
    for club in {pool[c]["club"] for c in sq}:
        assert sum(pool[c]["club"] == club for c in sq) <= 3
    assert sum(pool[c]["cost"] for c in sq) <= budget
    assert len(sol["xi"]) == 11 and set(sol["xi"]) <= set(sq)
    assert sol["captain"] in sol["xi"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_main_matches_brute_force(seed):
    pool = make_pool(seed)
    budget = 15 * 66
    sol = fh.solve(pool, budget, W)
    check_shape(pool, sol, budget)
    assert sol["objective"] == pytest.approx(brute(pool, budget), abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1])
def test_differential_matches_brute_force(seed):
    pool = make_pool(seed, shape=(3, 6, 6, 4))
    for c in pool.values():
        c["cost"] = 50  # cheap: the cap, not the budget, binds
    cap = {"owned_above": 20.0, "max_starters": 2}
    sol = fh.solve(pool, 15 * 50, W, cap)
    check_shape(pool, sol, 15 * 50)
    assert sol["objective"] == pytest.approx(brute(pool, 15 * 50, cap), abs=1e-6)


def test_sell_price_makes_the_best_team_affordable():
    pool = make_pool(3)
    # a star who is in the squad: his cost in the pool is his sell price (50), not now_cost.
    pool["FWD0"].update(pts=20.0, cost=50)
    for c in pool:
        if c != "FWD0":
            pool[c].update(cost=50, club=sum(map(ord, c)) % 7)
    budget = 15 * 50
    assert any("FWD0" in fh.solve(pool, budget, W)["squad"] for _ in [0])
    pool["FWD0"]["cost"] = 130          # at now_cost he no longer fits
    assert "FWD0" not in fh.solve(pool, budget, W)["squad"]


def test_infeasible_budget_returns_none():
    assert fh.solve(make_pool(0), 100, W) is None


def printed_xi_high(pool, sol, cap):
    pos = {c: pool[c]["position"] for c in pool}
    pts = {c: pool[c]["pts"] for c in pool}
    v = fh.value(sol["squad"], pos, pts, {})
    return [c for c in v["xi_ids"]
            if pool[c]["owned"] is None or pool[c]["owned"] > cap["owned_above"]]


def test_differential_cap_holds_on_the_printed_xi():
    cap = {"owned_above": 20.0, "max_starters": 2}
    tested = 0
    for seed in range(8):
        pool = make_pool(seed)
        sol = fh.solve(pool, 15 * 70, W, cap)
        if sol is None:      # this random pool has too many high-owned players for the cap
            continue
        tested += 1
        assert len(printed_xi_high(pool, sol, cap)) <= 2
        assert all(not (pool[c]["owned"] is None or pool[c]["owned"] > 20.0)
                   or c in sol["xi"] for c in sol["squad"])
    assert tested >= 2


def test_cheap_high_owned_keeper_outscoring_the_differential_keeper():
    pool = make_pool(4)
    for c in pool.values():
        c.update(cost=50, owned=1.0)
    pool["GKP0"].update(pts=6.0, owned=60.0)   # best keeper but high owned
    pool["GKP1"].update(pts=3.0, owned=1.0)
    pool["GKP2"].update(pts=1.0, owned=1.0)
    cap = {"owned_above": 20.0, "max_starters": 0}
    sol = fh.solve(pool, 15 * 50, W, cap)
    # GKP0 may not be in the 15 at all (he could only be a starter, and no start is allowed)
    assert "GKP0" not in sol["squad"]
    assert printed_xi_high(pool, sol, cap) == []


def test_none_ownership_counts_as_high():
    pool = make_pool(5)
    for c in pool.values():
        c.update(cost=50, owned=None)
    cap = {"owned_above": 20.0, "max_starters": 11}
    sol = fh.solve(pool, 15 * 50, W, cap)
    # all 15 count as high-owned: each must start, but only 11 can -> infeasible
    assert sol is None
    cap["max_starters"] = 0
    assert fh.solve(pool, 15 * 50, W, cap) is None


def test_cap_of_eleven_equals_main_objective():
    for seed in range(3):
        pool = make_pool(seed)
        for c in pool.values():
            c["owned"] = 1.0 if c["owned"] is None else c["owned"]
        main = fh.solve(pool, 15 * 70, W)
        diff = fh.solve(pool, 15 * 70, W, {"owned_above": 20.0, "max_starters": 11})
        # x <= s for high-owned still binds, so allow it only when the main team already
        # keeps every high-owned player in its XI; with a cap of 11 and no such need it ties
        # when high-owned players are never benched by the main team.
        assert diff["objective"] <= main["objective"] + 1e-6
    pool = make_pool(0)
    for c in pool.values():
        c["owned"] = 1.0
    assert fh.solve(pool, 15 * 70, W, {"owned_above": 20.0, "max_starters": 11})["objective"] \
        == pytest.approx(fh.solve(pool, 15 * 70, W)["objective"], abs=1e-6)


def test_value_is_gw_value_plus_best_xi_pts():
    pool = make_pool(6)
    sol = fh.solve(pool, 15 * 80, W)
    pos = {c: pool[c]["position"] for c in pool}
    pts = {c: pool[c]["pts"] for c in pool}
    pp = {c: 0.8 for c in pool}
    v = fh.value(sol["squad"], pos, pts, pp)
    gv = t.gw_value([(pos[c], pts[c], pp[c]) for c in sol["squad"]])
    top = max(pts[sol["squad"][i]] for i in gv["members"])
    assert v["value"] == pytest.approx(gv["value"] + top)
    assert pts[v["captain"]] == top


def test_main_objective_at_least_the_current_squads():
    pool = make_pool(7)
    cur = fh.solve(pool, 15 * 70, W)["squad"]      # any legal 15 stands in as "current"
    budget = sum(pool[c]["cost"] for c in cur)
    sol = fh.solve(pool, budget, W)
    only_cur = fh.solve({c: pool[c] for c in cur}, budget, W)
    assert only_cur["objective"] == pytest.approx(squad_best(cur, pool), abs=1e-6)
    assert sol["objective"] >= only_cur["objective"] - 1e-6


def test_first_sub_weight_prefers_one_real_bench_player():
    # With equal totals, a 0.2/0.1/0.1 bench beats the old flat weight only if the best bench
    # outfielder is the strongest: check the solver's objective counts him at 0.2.
    pool = make_pool(8)
    sol = fh.solve(pool, 15 * 80, W)
    assert sol["objective"] == pytest.approx(squad_best(sol["squad"], pool), abs=1e-6)


def test_chip_note():
    assert fh.chip_note(set(), 18) == "free hit available"
    assert fh.chip_note({6}, 19) == "free hit already used this half"
    assert fh.chip_note({6}, 20) == "free hit available"
    assert fh.chip_note({22}, 25) == "free hit already used this half"
