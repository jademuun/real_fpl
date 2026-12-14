"""Pure transfer logic on small made-up squads (no DB)."""

from real_fpl.transform import transfers as t


def tr(event, time, i, ic, o, oc):
    return {"event": event, "time": time, "opta_in": i, "element_in_cost": ic,
            "opta_out": o, "element_out_cost": oc}


def test_selling_price():
    assert t.selling_price(50, 51) == 50   # +0.1: half rounds down, you keep nothing
    assert t.selling_price(50, 53) == 51   # +0.3: keep 0.1
    assert t.selling_price(50, 48) == 48   # a fall passes through in full
    assert t.selling_price(50, 50) == 50


def test_purchase_price_latest_in_and_skips_freehit():
    trs = [tr(2, "2026-09-01", "a", 50, "x", 50),
           tr(5, "2026-10-01", "a", 55, "y", 50),
           tr(7, "2026-11-01", "a", 99, "z", 50)]  # GW7 is a free hit
    got = t.purchase_prices(["a", "b"], trs, {7}, {"a": 40, "b": 45})
    assert got == {"a": 55, "b": 45}


def test_current_squad_pending_transfer_and_freehit():
    picks = ["a", "b", "c"] + [f"x{n}" for n in range(12)]
    trs = [tr(4, "t1", "d", 60, "a", 50), tr(5, "t2", "e", 70, "b", 50)]
    squad, applied = t.current_squad(picks, 3, trs, {5})  # GW5 transfer undone by free hit
    assert "d" in squad and "a" not in squad and "b" in squad and len(applied) == 1
    assert t.bank_now(10, applied) == 10 + 50 - 60
    # transfers at or before the picks' gameweek are already in the picks
    squad, _ = t.current_squad(picks, 4, trs, set())
    assert "e" in squad and "b" not in squad and "d" not in squad


def test_best_xi_formation_limits():
    # 6 great DEF: only 5 can start; the 6th is wasted
    players = [("GKP", 1), ("GKP", 1)] + [("DEF", 10)] * 6 + [("MID", 1)] * 5 + [("FWD", 1)] * 3
    # 5 DEF (50) + 4 MID? d+m+f=10 -> 5 DEF, 2 MID, 3 FWD (5+2+3) = 50+2+3, GK 1
    total, members = t.best_xi(players)
    assert total == 1 + 50 + 2 + 3
    assert len(members) == 11 and sorted(players[i][0] for i in members).count("DEF") == 5


def squad15():
    pos = {}
    for i, p in enumerate(["GKP"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3):
        pos[f"p{i}"] = p
    return pos


def test_candidates_budget_club_bench_and_hit():
    pos = squad15()
    squad = list(pos)
    pts = {p: [2.0, 2.0, 2.0] for p in squad}
    pos.update({"ok": "FWD", "exp": "FWD", "club": "FWD", "gk": "GKP"})
    pts.update({"ok": [6.0] * 3, "exp": [9.0] * 3, "club": [9.0] * 3, "gk": [1.0] * 3})
    clubs = {p: f"C{p}" for p in pos}  # one club each, so only the A trio is crowded
    for p in ("p0", "p12", "p13"):
        clubs[p] = "A"   # 3 squad players at A: p0 GKP and two FWD
    clubs["club"] = "A"
    prices = {p: 50 for p in pos}
    prices["exp"] = 200
    sell = {p: 50 for p in squad}
    pool = ["ok", "exp", "club", "gk"]
    c = t.candidates(squad, pool, pos, clubs, prices, sell, 0, pts, free=0)
    ins = {(x["out"], x["in"]) for x in c}
    assert not any(i == "exp" for _, i in ins)          # over budget
    assert not any(i == "club" and clubs[o] != "A" for o, i in ins)  # 4th at club A
    assert any(i == "club" and clubs[o] == "A" for o, i in ins)      # swap inside club A is fine
    # bench-only upgrade: better GKP replacing the bench GKP changes nothing? gk=1 < 2 -> gain 0
    bench_gk = [x for x in c if x["out"] == "p1" and x["in"] == "gk"]
    assert bench_gk and bench_gk[0]["gain"] == 0
    # free == 0 -> -4 hit
    top = [x for x in c if x["in"] == "ok"][0]
    assert top["hit"] == 4 and top["net"] == top["gain"] - 4
    assert top["bank_after"] == 0
    assert t.candidates(squad, ["ok"], pos, clubs, prices, sell, 0, pts, free=1)[0]["hit"] == 0


def test_roll():
    assert t.roll(1)["free_next_week"] == 2 and t.roll(5)["free_next_week"] == 5


def test_current_squad_rejects_inconsistent_transfer():
    import pytest

    picks = [f"x{n}" for n in range(15)]
    with pytest.raises(ValueError, match="GW4.*ghost"):
        t.current_squad(picks, 3, [tr(4, "t1", "d", 60, "ghost", 50)], set())


# --- P(plays), bench cover, outlook, trend, urgency ---------------------------------

def test_p_plays_ratio_clip_and_missing():
    assert t.p_plays(2.0, 4.0) == 0.5
    assert t.p_plays(5.0, 4.0) == 1.0      # clipped above
    assert t.p_plays(-1.0, 4.0) == 0.0     # clipped below
    assert t.p_plays(None, 4.0) == 1.0     # no row
    assert t.p_plays(2.0, None) == 1.0
    assert t.p_plays(0.0, 0.0) == 1.0      # if_plays <= 0


def xi11(p_def=1.0, p_gk=1.0, n_def=4):
    """GKP + n_def DEF + MID + FWD to make 11. Returns (position, pts, P) triples."""
    mids, fwds = (10 - n_def) - 2, 2
    xi = [("GKP", 3.0, p_gk)] + [("DEF", 4.0, p_def)] * n_def
    xi += [("MID", 5.0, 1.0)] * mids + [("FWD", 6.0, 1.0)] * fwds
    assert len(xi) == 11
    return xi


def test_cover_zero_when_every_starter_has_p_one():
    bench = [("GKP", 2.0, 1.0), ("DEF", 3.0, 1.0), ("MID", 4.0, 1.0), ("FWD", 5.0, 1.0)]
    r = t.bench_cover(xi11(), bench)   # every starter P = 1: nobody ever misses
    assert r["cover"] == 0 and r["scenarios"] == 2048


def test_one_risky_starter_gets_half_the_best_legal_bench_player():
    xi = xi11()
    xi[1] = ("DEF", 4.0, 0.5)
    # best bench player is a GKP (illegal for a DEF), then MID 4.0 > DEF 3.0
    bench = [("GKP", 9.0, 1.0), ("MID", 4.0, 1.0), ("DEF", 3.0, 1.0), ("FWD", 1.0, 1.0)]
    r = t.bench_cover(xi, bench)
    # 4 DEF -> 3 DEF is legal, so the MID (4.0) comes in: 0.5 x 4.0
    assert abs(r["cover"] - 0.5 * 4.0) < 1e-9
    assert abs(r["prob_sum"] - 1.0) < 1e-9


def test_two_risky_def_one_bench_def_used_once():
    xi = xi11(n_def=3)          # 3 DEF: neither can be replaced by a MID/FWD
    xi[1] = ("DEF", 4.0, 0.5)
    xi[2] = ("DEF", 4.0, 0.5)
    bench = [("GKP", 1.0, 1.0), ("DEF", 3.0, 1.0), ("MID", 4.0, 1.0), ("FWD", 4.0, 1.0)]
    r = t.bench_cover(xi, bench)
    # one of them misses (prob 0.5) -> DEF 3.0; both miss (0.25) -> still only one DEF 3.0
    assert abs(r["cover"] - 0.75 * 3.0) < 1e-9
    first_order = 2 * 0.5 * 3.0
    assert r["cover"] < first_order
    assert abs(r["prob_sum"] - 1.0) < 1e-9 and r["scenarios"] == 2048


def test_gkp_covered_only_by_bench_gkp():
    xi = xi11(p_gk=0.6)
    bench = [("DEF", 9.0, 1.0), ("MID", 9.0, 1.0), ("FWD", 9.0, 1.0), ("GKP", 2.0, 1.0)]
    assert abs(t.bench_cover(xi, bench)["cover"] - 0.4 * 2.0) < 1e-9
    no_gk = [("DEF", 9.0, 1.0), ("MID", 9.0, 1.0), ("FWD", 9.0, 1.0), ("DEF", 2.0, 1.0)]
    assert t.bench_cover(xi, no_gk)["cover"] == 0.0


def test_cover_respects_formation():
    # 3 DEF in the XI, one misses: a bench MID would leave 2 DEF (illegal), the bench DEF is fine
    xi = xi11(n_def=3)
    xi[1] = ("DEF", 4.0, 0.5)
    bench = [("GKP", 1.0, 1.0), ("MID", 8.0, 1.0), ("FWD", 8.0, 1.0), ("DEF", 2.0, 1.0)]
    assert abs(t.bench_cover(xi, bench)["cover"] - 0.5 * 2.0) < 1e-9
    # a FWD at the FWD minimum (1) can't be replaced by a MID either
    xi = [("GKP", 3.0, 1.0)] + [("DEF", 4.0, 1.0)] * 4 + [("MID", 5.0, 1.0)] * 5 + [("FWD", 6.0, 0.5)]
    bench = [("GKP", 1.0, 1.0), ("MID", 8.0, 1.0), ("DEF", 8.0, 1.0), ("FWD", 2.0, 1.0)]
    assert abs(t.bench_cover(xi, bench)["cover"] - 0.5 * 2.0) < 1e-9


def test_eleven_uncertain_starters_probabilities_sum_to_one():
    xi = [("GKP", 3.0, 0.9)] + [("DEF", 4.0, 0.9)] * 4 + [("MID", 5.0, 0.9)] * 4 + [("FWD", 6.0, 0.9)] * 2
    bench = [("GKP", 1.0, 1.0), ("DEF", 2.0, 1.0), ("MID", 2.0, 1.0), ("FWD", 2.0, 1.0)]
    r = t.bench_cover(xi, bench)
    assert r["scenarios"] == 2048 and abs(r["prob_sum"] - 1.0) < 1e-9 and r["cover"] > 0


def test_gw_value_adds_cover_and_candidates_use_it():
    pos = squad15()
    squad = list(pos)
    pts = {p: [2.0] * 3 for p in squad}
    p_play = {p: [0.5] * 3 for p in squad}
    with_cover = t.squad_value(squad, pos, pts, p_play)
    without = t.squad_value(squad, pos, pts)
    assert all(a > b for a, b in zip(with_cover, without))
    assert t.squad_detail(squad, pos, pts, p_play)[0]["cover_info"]["scenarios"] == 2048


def test_outlook_blank_double_and_ease():
    assert t.ease(2) == 1.0 and t.ease(5) == 0.0 and abs(t.ease(3) - 2 / 3) < 1e-12
    fx = [
        {"gameweek": 18, "team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 5},
        # GW19 is a double for club 1 (home, then away) and a blank for club 2
        {"gameweek": 19, "team_h": 1, "team_a": 3, "team_h_difficulty": 2, "team_a_difficulty": 5},
        {"gameweek": 19, "team_h": 4, "team_a": 1, "team_h_difficulty": 3, "team_a_difficulty": 5},
        {"gameweek": 15, "team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 2},  # out of range
    ]
    o = t.club_outlooks(fx, 15)   # GW18 weight 0.6, GW19 weight 0.45
    assert abs(o[1] - (0.6 * 1.0 + 0.45 * (1.0 + 0.0))) < 1e-12   # double: two terms
    assert abs(o[2] - 0.6 * 0.0) < 1e-12 and 2 in o
    assert abs(o[3] - 0.45 * 0.0) < 1e-12
    assert o.get(9, 0.0) == 0.0                                    # blank adds 0


def test_trend_by_rank_and_price_flags():
    nets = list(range(-50, 50))            # 100 players, 5 % tails
    low, high = t.trend_cutoffs(nets)
    assert t.trend(49, low, high) == "up" and t.trend(45, low, high) == "up"
    assert t.trend(44, low, high) == "flat"
    assert t.trend(-50, low, high) == "down" and t.trend(-45, low, high) == "flat"
    zeros = [0] * 100                      # all tied at 0: no trend
    lo, hi = t.trend_cutoffs(zeros)
    assert t.trend(0, lo, hi) == "flat"
    # buy: rise blocks the move: only trending up with nothing left in the bank
    assert t.buy_rise_blocks("up", 0) and not t.buy_rise_blocks("up", 1) and not t.buy_rise_blocks("flat", 0)
    # sell: drop costs 0.1: paid 50, now 51 -> selling 50 either way (drop costs nothing)
    assert not t.sell_drop_costs("down", 50, 51)
    # paid 50, now 53 -> selling 51; now 52 -> 51? 50+1 = 51 -> same; now 54 -> 52, at 53 -> 51: drop costs
    assert t.sell_drop_costs("down", 50, 54) and not t.sell_drop_costs("down", 50, 53)
    assert t.sell_drop_costs("down", 50, 49) and not t.sell_drop_costs("flat", 50, 49)


# --- Reference implementation: naive, written straight from the spec ------------------
# Deliberately shares no helper with the fast code, so a bug in either shows up as a
# difference. Slow (C(15,11) x 2^11), hence only a handful of squads.

def naive_cover(players):
    """players = 15 (position, pred_points, P). Returns (cover, sum of scenario probs)."""
    import itertools

    lim = {"DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
    order = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}

    def legal(counts):
        return all(lim[k][0] <= counts[k] <= lim[k][1] for k in lim)

    best = None
    for combo in itertools.combinations(range(15), 11):
        counts = {k: sum(1 for i in combo if players[i][0] == k) for k in ("GKP", *lim)}
        if counts["GKP"] == 1 and legal(counts):
            total = sum(players[i][1] for i in combo)
            if best is None or total > best[0]:
                best = (total, combo)
    xi = sorted((players[i] for i in best[1]), key=lambda p: (order[p[0]], -p[1]))
    bench = sorted((players[i] for i in range(15) if i not in best[1]), key=lambda p: -p[1])

    cover = prob_sum = 0.0
    for missing in itertools.product([False, True], repeat=11):
        prob = 1.0
        for gone, p in zip(missing, xi):
            prob *= (1 - p[2]) if gone else p[2]
        prob_sum += prob
        counts = {k: sum(1 for p in xi if p[0] == k) for k in lim}
        used, gain = set(), 0.0
        for gap in (p for gone, p in zip(missing, xi) if gone):  # xi is in GKP-first order
            for b, sub in enumerate(bench):
                if b in used:
                    continue
                if gap[0] == "GKP" or sub[0] == "GKP":
                    if gap[0] == sub[0]:
                        used.add(b); gain += sub[1]
                        break
                    continue
                after = dict(counts)
                after[gap[0]] -= 1
                after[sub[0]] += 1
                if legal(after):
                    counts = after
                    used.add(b); gain += sub[1]
                    break
        cover += prob * gain
    return cover, prob_sum


def test_cover_matches_naive_reference_hand_built_squad():
    squad = (
        [("GKP", 4.0, 0.95), ("GKP", 1.5, 0.9)]
        + [("DEF", 5.0, 0.95), ("DEF", 4.5, 0.2), ("DEF", 4.0, 0.9), ("DEF", 3.0, 0.9), ("DEF", 2.0, 0.85)]
        + [("MID", 7.0, 0.95), ("MID", 6.0, 0.6), ("MID", 5.0, 0.9), ("MID", 3.5, 0.85), ("MID", 1.0, 0.9)]
        + [("FWD", 8.0, 0.95), ("FWD", 5.5, 0.7), ("FWD", 2.5, 0.9)]
    )
    want, prob_sum = naive_cover(squad)
    assert abs(prob_sum - 1.0) < 1e-9 and want > 0
    got = t.gw_value(squad)["cover"]
    assert abs(got - want) < 1e-9


def test_cover_matches_naive_reference_random_squads():
    import random

    rng = random.Random(20261214)
    for _ in range(30):
        positions = ["GKP"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
        squad = [(p, rng.uniform(0, 8), rng.uniform(0.05, 1.0)) for p in positions]
        want, prob_sum = naive_cover(squad)
        assert abs(prob_sum - 1.0) < 1e-9
        assert abs(t.gw_value(squad)["cover"] - want) < 1e-9
