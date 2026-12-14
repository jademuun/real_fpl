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
    assert t.best_xi(players) == 1 + 50 + 2 + 3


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
