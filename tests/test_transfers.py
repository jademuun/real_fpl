"""Transfer logic on small made-up squads; only the rest note's loader uses the test DB."""

from datetime import datetime, timedelta, timezone

import pytest

from real_fpl import db
from real_fpl.transfers import rest_factors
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


def _book(rows):
    """Ratings with mu = 1, H = 1 (so the venue drops out) and the given (t, team, att, def)."""
    from real_fpl.transform.difficulty import Ratings
    return Ratings([{"t": t_, "team": tm, "att": a, "def": d, "mu": 1.0, "home": 1.0}
                    for t_, tm, a, d in rows])


def test_outlook_blank_double_unrated_and_two_sides():
    assert t.ease(3) == 1.0 and t.ease(10) == 0.0 and abs(t.ease(6) - 4 / 7) < 1e-12
    # Opponent ratings at t = 15 (the decision gameweek, so the cap lets them be used):
    #   club 2: att 1.0 def 1.5 -> xg_for_avg 1.5 -> attack 5;  xg_against_avg 1.0 -> defence 2
    #   club 3: att 1.5 def 1.0 -> xg_for_avg 1.0 -> attack 9;  xg_against_avg 1.5 -> defence 6
    #   club 4: att 1.0 def 1.0 -> attack 9, defence 2
    book = _book([(15, 1, 1.0, 1.0), (15, 2, 1.0, 1.5), (15, 3, 1.5, 1.0), (15, 4, 1.0, 1.0)])
    fx = [
        {"gameweek": 18, "team_h": 1, "team_a": 2},
        # GW19 is a double for club 1 (home, then away) and a blank for club 2
        {"gameweek": 19, "team_h": 1, "team_a": 3},
        {"gameweek": 19, "team_h": 4, "team_a": 1},
        {"gameweek": 15, "team_h": 1, "team_a": 2},  # out of range
    ]
    o = t.club_outlooks(fx, 15, book)   # GW18 weight 0.6, GW19 weight 0.45
    # club 1's two sides differ: attack 5 / 9 / 9, defence 2 / 6 / 2
    assert abs(o[1]["attack"] - (0.6 * t.ease(5) + 0.45 * (t.ease(9) + t.ease(9)))) < 1e-12
    assert abs(o[1]["defence"] - (0.6 * t.ease(2) + 0.45 * (t.ease(6) + t.ease(2)))) < 1e-12
    assert o[1]["attack"] != o[1]["defence"]
    # club 2 plays GW18 only (blank in GW19 adds 0): it meets club 1 (attack 9, defence 2 here)
    assert abs(o[2]["attack"] - 0.6 * t.ease(9)) < 1e-12 and 2 in o
    assert 9 not in o                                   # a club without fixtures is absent
    # an unrated fixture (club 9 has no rating row) makes club 1's sum None, not a sum too low
    fx2 = fx + [{"gameweek": 20, "team_h": 1, "team_a": 9}]
    o2 = t.club_outlooks(fx2, 15, book)
    assert o2[1] == {"attack": None, "defence": None}
    assert o2[9]["attack"] is not None            # club 9's own fixture is against a rated club
    assert o2[2] == o[2]
    # no ratings at all: every club in range is None
    o3 = t.club_outlooks(fx, 15)
    assert o3[1] == {"attack": None, "defence": None}


def test_outlook_never_uses_a_rating_after_the_decision_gameweek():
    early = _book([(10, 1, 1.0, 1.0), (10, 2, 1.0, 1.5)])
    late = _book([(10, 1, 1.0, 1.0), (10, 2, 1.0, 1.5), (16, 1, 1.0, 1.0), (16, 2, 1.0, 3.0)])
    fx = [{"gameweek": 18, "team_h": 1, "team_a": 2}]
    assert t.club_outlooks(fx, 15, early) == t.club_outlooks(fx, 15, late)   # t = 16 is after D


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


# --- "May be rested" (012c-a) ---------------------------------------------------

SAT = datetime(2026, 12, 19, 15, tzinfo=timezone.utc)      # the next league match
TUE = datetime(2026, 12, 16, 20, tzinfo=timezone.utc)      # a cup match 2.8 days earlier
REGULAR = [1, 1, 1, 1]


def rested(**change):
    args = {"position": "MID", "age": 31, "starts": REGULAR, "cup_minutes": 60,
            "cup_kickoff": TUE, "next_kickoff": SAT, **change}
    return t.may_be_rested(**args)


def test_rest_note_each_condition_at_its_limit():
    assert rested()                                        # 31 and 60 are just inside
    assert not rested(age=30)
    assert not rested(cup_minutes=59)
    assert not rested(position="GKP")
    gap = timedelta(days=3.2)
    assert rested(cup_kickoff=SAT - gap + timedelta(minutes=1))
    assert not rested(cup_kickoff=SAT - gap)               # "less than", so exactly 3.2 is out
    assert not rested(cup_kickoff=SAT + timedelta(days=1))  # stale predictions: cup came after


@pytest.mark.parametrize("missing", ["position", "age", "cup_minutes", "cup_kickoff", "next_kickoff"])
def test_rest_note_unknown_means_no_note(missing):
    assert not rested(**{missing: None})


def test_regular_share_and_last_four():
    assert t.is_regular([1, 0, 0, 1, 1])                   # 3 of 5 = 60 %, 2 of the last 4
    assert not t.is_regular([1, 1, 1, 0, 0, 0, 1, 1, 0, 0])  # 5 of 10
    assert t.is_regular([1] * 6 + [0, 0, 1, 1])
    assert not t.is_regular([1] * 6 + [0, 0, 0, 1])        # 70 %, but 1 of the last 4
    assert not t.is_regular([])
    # Exactly 60 % must count at every season length, whatever 0.6 * n rounds to.
    assert all(t.is_regular([0] * (2 * k) + [1] * (3 * k)) for k in range(1, 8))


def test_age_turns_on_the_birthday():
    assert t.age_on("1995-12-19", SAT) == 31
    assert t.age_on("1995-12-20", SAT) == 30
    assert t.age_on(None, SAT) is None and t.age_on("", SAT) is None


def test_cup_after_window():
    def m(delta):
        return {"status": "U", "kickoff": SAT + delta}
    edge, late = m(timedelta(days=4.5)), m(timedelta(days=4.5, minutes=1))
    assert t.cup_after([late, edge], SAT) is edge
    assert t.cup_after([late, m(timedelta(days=-1))], SAT) is None
    assert t.cup_after([edge], None) is None


NOW = datetime(2026, 12, 17, 9, tzinfo=timezone.utc)
S = "2026-27"
INFO = {"p1": {"club_id": 1, "position": "MID"}}


@pytest.fixture
def conn(dsn):
    """Club 1 (PL id 101) has played 4 league matches, then a cup match on 16 Dec; GW16 is next."""
    c = db.connect(dsn)
    db.init_db(c)
    db.upsert(c, "teams", [{"season": S, "fpl_team_id": i, "pl_team_id": 100 + i, "name": f"T{i}"}
                           for i in (1, 2)], key=("season", "fpl_team_id"))
    db.upsert(c, "players", [{"opta_code": "p1", "birth_date": "1990-01-01"}], key=("opta_code",))
    days = ["2026-11-21", "2026-11-28", "2026-12-05", "2026-12-12"]
    db.upsert(c, "fixtures", [
        {"season": S, "fpl_fixture_id": n, "gameweek": 12 + n, "kickoff_utc": f"{day}T15:00:00Z",
         "team_h": 1, "team_a": 2, "finished": 1} for n, day in enumerate(days)]
        + [{"season": S, "fpl_fixture_id": 9, "gameweek": 16, "kickoff_utc": "2026-12-19T15:00:00Z",
            "team_h": 2, "team_a": 1, "finished": 0}], key=("season", "fpl_fixture_id"))
    db.upsert(c, "player_gw", [
        {"season": S, "gameweek": 12 + n, "opta_code": "p1", "fpl_fixture_id": n,
         "kickoff_utc": f"{day}T15:00:00Z", "minutes": 80, "starts": 1} for n, day in enumerate(days)],
        key=("season", "gameweek", "opta_code", "fpl_fixture_id"))
    cup(c, 50, "2026-12-16T20:00:00Z", "C")
    cup(c, 51, "2026-12-22T20:00:00Z", "U")
    lineup(c, 50, {"p1": 90})
    c.commit()
    yield c
    c.close()


def cup(c, match, kickoff, status):
    db.upsert(c, "cup_fixtures", [{
        "pl_fixture_id": match, "season": S, "competition": "UCL", "kickoff_utc": kickoff,
        "home_pl_team_id": 999, "away_pl_team_id": 101, "home_name": "PSG", "away_name": "T1",
        "status": status, "extra_time": 0}], key=("pl_fixture_id",))


def lineup(c, match, minutes, n_started=11):
    """p1 etc. with these minutes, plus unnamed team-mates up to n_started starters."""
    squad = {**minutes, **{f"x{k}": 90 for k in range(n_started - len(minutes))}}
    db.upsert(c, "cup_player_match", [
        {"pl_fixture_id": match, "opta_code": p, "pl_team_id": 101, "started": 1, "came_on": 0,
         "minutes": m} for p, m in squad.items()], key=("pl_fixture_id", "opta_code"))


def facts(c, gw=16):
    return rest_factors(c, S, gw, INFO, NOW)["p1"]


def test_loader_note_and_facts(conn):
    assert facts(conn) == {
        "age": 36, "minutes_7d": 170, "may_be_rested": True,
        "cup_after": {"competition": "UCL", "opponent": "PSG", "kickoff_utc": "2026-12-22T20:00:00Z"}}


def test_loader_unfinished_cup_match_is_ignored(conn):
    conn.execute("UPDATE cup_fixtures SET status = 'L' WHERE pl_fixture_id = 50")
    f = facts(conn)
    assert not f["may_be_rested"] and f["minutes_7d"] == 80


def test_loader_only_the_latest_cup_match_counts(conn):
    cup(conn, 49, "2026-12-16T12:00:00Z", "C")
    lineup(conn, 49, {"p1": 90})
    lineup(conn, 50, {"p1": 10})
    assert not facts(conn)["may_be_rested"]


def test_loader_no_lineup_or_forgotten_starter_is_unknown(conn):
    conn.execute("DELETE FROM cup_player_match")
    assert (facts(conn)["may_be_rested"], facts(conn)["minutes_7d"]) == (False, None)
    lineup(conn, 50, {}, n_started=10)
    assert facts(conn)["minutes_7d"] is None
    lineup(conn, 50, {}, n_started=11)                     # complete without him: not in the squad
    assert (facts(conn)["may_be_rested"], facts(conn)["minutes_7d"]) == (False, 80)


def test_loader_no_birth_date(conn):
    conn.execute("UPDATE players SET birth_date = NULL")
    assert facts(conn)["age"] is None and not facts(conn)["may_be_rested"]


def test_loader_blank_gameweek(conn):
    f = facts(conn, gw=17)
    assert (f["age"], f["cup_after"], f["may_be_rested"]) == (36, None, False)


def test_loader_double_gameweek_uses_the_first_match(conn):
    db.upsert(conn, "fixtures", [{
        "season": S, "fpl_fixture_id": 10, "gameweek": 16, "kickoff_utc": "2026-12-23T20:00:00Z",
        "team_h": 1, "team_a": 2, "finished": 0}], key=("season", "fpl_fixture_id"))
    assert facts(conn)["may_be_rested"]


def test_loader_finished_match_without_stats_is_not_a_missed_match(conn):
    conn.execute("UPDATE player_gw SET minutes = 0, starts = 0 WHERE fpl_fixture_id = 3")
    f = facts(conn)
    assert f["may_be_rested"] and f["minutes_7d"] is None


def test_loader_without_cup_tables_or_matches(conn):
    conn.execute("DELETE FROM cup_player_match")
    conn.execute("DELETE FROM cup_fixtures")
    none = {"age": 36, "minutes_7d": 80, "cup_after": None, "may_be_rested": False}
    assert facts(conn) == none
    conn.execute("DROP TABLE cup_player_match, cup_fixtures")
    assert facts(conn) == none
