"""Stats maths, checked against numbers worked out by hand."""

from __future__ import annotations

import math

import pytest

from real_fpl.web import stats


def test_linear_fit_by_hand():
    # xbar 2.5, ybar 5, Sxx 5, Sxy 11 -> slope 2.2, intercept -0.5;
    # residuals .3 .1 -1.1 .7 -> SSE 1.8 -> s = sqrt(1.8 / 2).
    fit = stats.linear_fit([1, 2, 3, 4], [2, 4, 5, 9])
    assert fit.slope == pytest.approx(2.2)
    assert fit.intercept == pytest.approx(-0.5)
    assert fit.s == pytest.approx(math.sqrt(0.9))


def test_fit_needs_spread():
    assert stats.linear_fit([1, 2], [1, 2]) is None        # too few points
    assert stats.linear_fit([3, 3, 3], [1, 2, 3]) is None  # one price only


def test_band_is_narrowest_at_the_mean_price():
    fit = stats.linear_fit([1, 2, 3, 4, 5], [1, 3, 2, 5, 4])
    width = lambda x: (lambda lo, hi: hi - lo)(*stats.prediction_band(fit, x))
    assert width(3) < width(1) and width(3) < width(5)
    lo, hi = stats.prediction_band(fit, 3)
    assert (lo + hi) / 2 == pytest.approx(fit.predict(3))


def test_residual_z_sign():
    fit = stats.linear_fit([1, 2, 3, 4], [2, 4, 5, 9])
    assert stats.residual_z(fit, 2, 10) > 0 > stats.residual_z(fit, 2, 0)


def test_poisson_cdf_by_hand():
    assert stats.poisson_cdf(0, 2) == pytest.approx(math.exp(-2))
    assert stats.poisson_cdf(1, 2) == pytest.approx(3 * math.exp(-2))
    assert stats.poisson_cdf(-1, 2) == 0.0


def test_poisson_p():
    assert stats.poisson_p(0, 3.0) == pytest.approx(2 * math.exp(-3))  # 0.0996
    assert stats.poisson_p(4, 4.0) == 1.0          # exactly as expected
    assert stats.poisson_p(8, 2.0) < 0.01          # 8 G+A from 2 xGI: not luck
    assert stats.poisson_p(3, 4.0) > 0.5           # 3 from 4: very normal


def _row(code, price, points, minutes=900, available=990, goals=0, assists=0, xgi=1.0,
         pos="MID"):
    return {"opta_code": code, "web_name": code, "team": "ARS", "position": pos,
            "price": price, "points": points, "minutes": minutes, "available": available,
            "starts": minutes // 90, "goals": goals, "assists": assists, "xgi": xgi}


def test_analyse_finds_value_outlier_and_skips_cameos():
    rows = [_row(f"p{i}", 4.5 + i * 0.5, 20 + i * 5) for i in range(12)]
    rows.append(_row("bargain", 5.0, 120))             # far above the line
    rows.append(_row("cameo", 5.0, 30, minutes=60))    # under 270 min: ignored
    r = stats.analyse(rows)
    assert r["n_players"] == 13
    assert [p["name"] for p in r["value"]["over"]] == ["bargain"]
    assert all(p["name"] != "cameo" for p in r["value"]["points"])


def test_analyse_minutes_and_finishing():
    rows = [_row(f"p{i}", 6.0, 40, minutes=900, available=990) for i in range(5)]
    rows.append(_row("supersub", 6.0, 40, minutes=300, available=990))  # 12 pts/90, 30%
    rows.append(_row("sniper", 8.0, 80, goals=9, assists=1, xgi=2.5, pos="FWD"))
    rows.append(_row("keeper", 4.5, 40, xgi=0.0, pos="GKP"))
    r = stats.analyse(rows)
    assert [p["name"] for p in r["minutes"]["part_timers"]] == ["supersub"]
    assert [p["name"] for p in r["xgi"]["over"]] == ["sniper"]
    assert all(p["pos"] != "GKP" for p in r["xgi"]["points"])


def _spread(n=20):
    """n regulars at rising prices, points scattered around a line."""
    return [_row(f"p{i}", 4.5 + i * 0.4, 30 + i * 4 + (7 if i % 2 else -7),
                 minutes=900, available=990, goals=i % 4, xgi=1.5) for i in range(n)]


def test_highlight_never_moves_the_fit():
    rows = _spread()
    fits = {hl: stats.analyse(rows, highlight=hl, mine={"p3"})["value"]["fit"]
            for hl in stats.HIGHLIGHTS}
    assert fits["best"] == fits["mine"] == fits["none"]


def test_highlight_best_names_everyone_above_the_band_and_nobody_below():
    rows = _spread() + [_row("star", 5.0, 150, minutes=900, available=990)]
    r = stats.analyse(rows, highlight="best")
    named = {p["name"] for p in r["value"]["points"] if p["hl"]}
    assert named == {p["name"] for p in r["value"]["over"]} == {"star"}


def test_nailed_needs_minutes_and_above_median_scoring():
    rows = [_row(f"avg{i}", 6.0, 40, minutes=900, available=990) for i in range(6)]  # 4 pts/90
    rows += [
        _row("nailed", 6.0, 90, minutes=900, available=990),    # 91%, 9 pts/90
        _row("ok", 6.0, 70, minutes=900, available=990),        # 91%, 7 pts/90
        _row("rotated", 6.0, 70, minutes=700, available=990),   # 71%: neither list
        _row("cameo", 6.0, 40, minutes=300, available=990),     # 30%, 12 pts/90
    ]
    m = stats.analyse(rows)["minutes"]
    assert [p["name"] for p in m["nailed"]] == ["nailed", "ok"]
    assert [p["name"] for p in m["part_timers"]] == ["cameo"]


def test_returns_on_the_way_needs_a_real_gap_minutes_and_fitness_most_xgi_first():
    rows = [_row(f"m{i}", 6.0, 40, goals=1, xgi=1.0) for i in range(8)]   # exactly on xGI
    hurt = _row("hurt", 8.0, 50, goals=1, xgi=9.0)
    hurt.update(status="i")
    rows += [
        _row("big", 8.0, 50, goals=5, xgi=7.0),                     # 2.0 behind, xGI 7
        _row("gap", 8.0, 50, goals=1, xgi=4.0),                     # 3.0 behind, xGI 4
        _row("noise", 8.0, 50, goals=6, xgi=6.5),                   # only 0.5 behind
        _row("bench", 8.0, 30, goals=0, xgi=6.0, minutes=400),      # 40% of minutes
        hurt,                                                       # out injured
    ]
    x = stats.analyse(rows)["xgi"]
    assert [p["name"] for p in x["due"]] == ["big", "gap"]


def test_highlight_mine_and_none():
    mine = stats.analyse(_spread(), highlight="mine", mine={"p3", "p7"})
    assert {p["code"] for p in mine["value"]["points"] if p["hl"]} == {"p3", "p7"}
    assert all(p["hl"] == ("mine" if p["code"] in {"p3", "p7"} else None)
               for p in mine["minutes"]["points"])
    none = stats.analyse(_spread(), highlight="none")
    assert not any(p["hl"] for p in none["value"]["points"] + none["xgi"]["points"])


def test_verdicts_compare_within_position():
    # Same price and points, but DEFs score little and FWDs a lot: a 60-point
    # player is great for a defender and poor for a forward.
    defs = [_row(f"d{i}", 5.0 + i * 0.1, 30 + i, pos="DEF") for i in range(10)]
    fwds = [_row(f"f{i}", 5.0 + i * 0.1, 90 + i, pos="FWD") for i in range(10)]
    star_def = _row("dstar", 5.5, 60, pos="DEF")
    weak_fwd = _row("fweak", 5.5, 60, pos="FWD")
    cameo = _row("cameo", 5.5, 60, minutes=100, pos="DEF")
    v = stats.verdicts(defs + fwds + [star_def, weak_fwd, cameo], {"dstar", "fweak", "cameo"})
    assert v["dstar"]["value"]["z"] > 1 and ("beats his price", "ok") in v["dstar"]["flags"]
    assert v["fweak"]["value"]["z"] < -1 and ("below his price", "bad") in v["fweak"]["flags"]
    assert "cameo" not in v  # under 270 minutes: no verdict


def _buy_row(code, team="ARS", pos="MID", minutes=900, status="a", **kw):
    r = _row(code, 6.0, 40, minutes=minutes, pos=pos)
    r.update(team=team, status=status, now_price=6.0, owned=5.0, **kw)
    return r


def _buys(rows, predicted, teams=("ARS",), n=5, positions=None):
    # Filler players at other clubs give the price line some spread to fit.
    filler = [_row(f"fill{i}", 4.5 + i * 0.5, 20 + i * 5) for i in range(12)]
    for r in filler:
        r.update(team="ZZZ", status="a")
    z = stats.analyse(rows + filler, highlight="none")["value"]["points"]
    return stats.best_buys_by_team(rows + filler, z, predicted, list(teams), n, positions)


def test_best_buys_rank_by_prediction_not_z():
    # "low" scores far below his price (negative z) but has the top prediction.
    rows = [_buy_row(f"a{i}") for i in range(6)] + [_row("low", 6.0, 0, pos="MID")]
    rows[-1].update(team="ARS", status="a")
    got = _buys(rows, {"low": 9.0, "a0": 3.0, "a1": 3.0, "a2": 5.0})
    names = [p["code"] for p in got["ARS"]]
    assert names[0] == "low" and got["ARS"][0]["z"] < 0
    assert names[1] == "a2"
    assert names[-1] in {"a3", "a4", "a5"}      # no prediction: last


def test_best_buys_leave_out_ruled_out_keep_doubtful():
    rows = [_buy_row("fit")] + [_buy_row(f"{s}x", status=s) for s in stats.OUT] \
        + [_buy_row("doubt", status="d", chance=50)]
    got = [p["code"] for p in _buys(rows, {r["opta_code"]: 1.0 for r in rows})["ARS"]]
    assert sorted(got) == ["doubt", "fit"]
    assert [p for p in _buys(rows, {})["ARS"] if p["code"] == "doubt"][0]["chance"] == 50


def test_best_buys_keep_a_player_under_270_minutes_without_z():
    rows = [_buy_row(f"a{i}") for i in range(6)] + [_buy_row("cameo", minutes=100)]
    got = {p["code"]: p for p in _buys(rows, {"cameo": 8.0})["ARS"]}
    assert got["cameo"]["z"] is None and got["cameo"]["xgi90"] is None
    assert list(got)[0] == "cameo"


def test_best_buys_at_most_n_per_club_and_ties_by_z_then_name():
    rows = [_buy_row(f"p{i}") for i in range(10)] + [_buy_row("other", team="LIV")]
    got = _buys(rows, {r["opta_code"]: 2.0 for r in rows}, teams=("ARS", "LIV", "CHE"))
    assert len(got["ARS"]) == 5 and len(got["LIV"]) == 1 and got["CHE"] == []
    # Same prediction: higher z first, then name.
    rows = [_buy_row("a"), _buy_row("b"), _buy_row("c")]
    rows[2]["points"] = 80
    assert [p["code"] for p in _buys(rows, {"a": 1.0, "b": 1.0, "c": 1.0})["ARS"]] == ["c", "a", "b"]


def test_best_buys_positions_filter_before_the_limit():
    # Seven DEF/GKP out-predict three MID/FWD: the attack list must still be those three, and
    # the limit of 5 counts players of the chosen positions only.
    rows = ([_buy_row(f"d{i}", pos="DEF") for i in range(6)] + [_buy_row("k", pos="GKP")]
            + [_buy_row(f"m{i}", pos="MID") for i in range(3)] + [_buy_row("f", pos="FWD")])
    pred = {**{f"d{i}": 9.0 for i in range(6)}, "k": 9.0, "m0": 1.0, "m1": 2.0, "m2": 3.0, "f": 4.0}
    atk = [p["code"] for p in _buys(rows, pred, positions=("MID", "FWD"))["ARS"]]
    assert atk == ["f", "m2", "m1", "m0"]
    dfn = _buys(rows, pred, positions=("DEF", "GKP"))["ARS"]
    assert len(dfn) == 5 and {p["pos"] for p in dfn} <= {"DEF", "GKP"}
    only_fwd = _buys(rows, pred, positions=("FWD",))["ARS"]
    assert [p["code"] for p in only_fwd] == ["f"]
    assert len(_buys(rows, pred)["ARS"]) == 5                    # no filter: the default of 5


def test_best_buys_z_does_not_depend_on_the_positions_shown():
    # z is fitted by the caller on all positions; the filter only picks who is listed
    rows = [_buy_row(f"m{i}", pos="MID") for i in range(3)] + [_buy_row("d", pos="DEF")]
    all_z = {p["code"]: p["z"] for p in _buys(rows, {})["ARS"]}
    some = {p["code"]: p["z"] for p in _buys(rows, {}, positions=("MID",))["ARS"]}
    assert some and all(all_z[c] == z for c, z in some.items())


def test_best_buys_without_predictions_order_by_z():
    rows = [_buy_row(f"a{i}") for i in range(6)]
    for i, r in enumerate(rows):
        r["points"] = 10 * i
    rows.append(_buy_row("cameo", minutes=100))
    got = [p["code"] for p in _buys(rows, None)["ARS"]]
    assert got == ["a5", "a4", "a3", "a2", "a1"]            # a0 is 6th and cameo (no z) 7th: cut
    assert [p["code"] for p in _buys(rows, {})["ARS"]] == got


def test_minutes_use_recent_share_and_leave_out_players_out_now():
    rows = [_row(f"avg{i}", 6.0, 40) for i in range(6)]                       # 4 pts/90
    back = _row("back", 6.0, 60, minutes=600, available=990)   # 61% of the season...
    back.update(recent_minutes=450, recent_available=450)      # ...but every minute lately
    hurt = _row("hurt", 6.0, 90, minutes=900, available=990)
    hurt.update(status="i", news="Knee injury")
    doubt = _row("doubt", 6.0, 80, minutes=900, available=990)
    doubt.update(status="d", chance=75)
    m = stats.analyse(rows + [back, hurt, doubt])["minutes"]
    assert "back" in [p["name"] for p in m["nailed"]]          # judged on now, not September
    assert [p["name"] for p in m["out_now"]] == ["hurt"]
    assert "hurt" not in [p["name"] for p in m["nailed"] + m["part_timers"]]
    assert "doubt" in [p["name"] for p in m["nailed"]]         # doubtful still listed



def _m(minutes=90, xgi=0.0, g=0, a=0, xgc=1.0, cs=0, pts=0):
    return {"min": minutes, "pts": pts, "xgi": xgi, "g": g, "a": a, "xgc": xgc, "cs": cs}


def _pl(name, pos, base, win):
    return {"name": name, "pos": pos, "matches": list(base) + list(win)}


def test_risers_mid_ranks_by_expected_output_per_club_match():
    # The human's example: A 0 -> 100% minutes, xGI/90 0 -> 0.05;
    # B 10% -> 85% minutes, xGI/90 0.02 -> 0.6. B must rank above A.
    a = _pl("A", "MID", [_m(0, 0)] * 6, [_m(90, 0.05)] * 3)
    b = _pl("B", "MID", [_m(9, 0.02 * 9 / 90)] * 6, [_m(76.5, 0.6 * 76.5 / 90)] * 3)
    got = stats.risers([a, b], "MID")
    assert [r["name"] for r in got] == ["B", "A"]
    assert got[0]["score_delta"] == pytest.approx(0.6 * 0.85 - 0.02 * 0.1)
    assert stats.risers([a, b], "DEF") == []           # other positions are not ranked here


def test_risers_gi_is_shown_not_ranked():
    lucky = _pl("lucky", "MID", [_m(90, 0.2)] * 6, [_m(90, 0.2, g=1, a=1)] * 3)
    real = _pl("real", "MID", [_m(90, 0.2)] * 6, [_m(90, 0.5)] * 3)
    got = stats.risers([lucky, real], "MID")
    assert [r["name"] for r in got] == ["real", "lucky"]
    assert got[1]["score_delta"] == pytest.approx(0) and (got[1]["goals_win"], got[1]["assists_win"]) == (3, 3)


def test_risers_missed_match_counts_and_exclusions():
    gone = _pl("gone", "MID", [_m(90, 0.3)] * 6, [_m(0, 0)] * 3)
    short = _pl("short", "MID", [_m(90, 0.1)] * 3, [_m(90, 0.9)] * 3)
    assert stats.risers([gone, short], "MID") == []    # no minutes lately / baseline too short
    up = _pl("up", "MID", [_m(90, 0.1)] * 4, [_m(90, 0.5)] * 3)
    r = stats.risers([up], "MID")[0]
    assert r["rate"] == pytest.approx(0.4) and r["role"] == pytest.approx(0)
    assert r["minutes_share_delta"] == pytest.approx(0)
    benched = _pl("b", "MID", [_m(0, 0)] * 4, [_m(90, 0.5)] * 3)
    b = stats.risers([benched], "MID")[0]               # no baseline minutes: all Role
    assert b["rate"] == pytest.approx(0) and b["role"] == pytest.approx(b["score_delta"])


def test_risers_def_ignores_lucky_clean_sheets_and_ranks_starters():
    xgc = 1.5
    lucky = _pl("lucky", "DEF", [_m(90, xgc=xgc)] * 6,
                [_m(90, xgc=xgc, cs=1), _m(90, xgc=xgc, cs=1), _m(90, xgc=xgc)])
    starter = _pl("starter", "DEF", [_m(0, xgc=0)] * 6, [_m(90, xgc=xgc)] * 3)
    got = stats.risers([lucky, starter], "DEF")
    assert [r["name"] for r in got] == ["starter", "lucky"]
    assert got[1]["score_delta"] == pytest.approx(0) and got[1]["cs_win"] == 2
    assert got[0]["score_delta"] == pytest.approx(4 * math.exp(-xgc))


def test_risers_def_uses_only_60_plus_minutes_and_kappa():
    # 59 minutes earns nothing; 60 does. kappa scales the score (and delta).
    p = _pl("p", "DEF", [_m(59, xgc=0.5)] * 4, [_m(60, xgc=0.5)] * 3)
    r1 = stats.risers([p], "DEF")[0]
    assert r1["score_base"] == 0 and r1["score_win"] == pytest.approx(4 * math.exp(-0.5))
    r2 = stats.risers([p], "DEF", kappa=0.5)[0]
    assert r2["score_delta"] == pytest.approx(0.5 * r1["score_delta"])


def test_risers_role_plus_rate_equals_delta_on_random_inputs():
    import random
    rng = random.Random(7)
    for _ in range(200):
        def ms(n):
            return [_m(rng.choice([0, 0, 20, 60, 75, 90]), rng.random(), xgc=rng.random() * 2.5)
                    for _ in range(n)]
        for pos in ("MID", "DEF"):
            kappa = rng.uniform(0.3, 1.2)
            got = stats.risers([_pl("x", pos, ms(rng.randint(4, 12)), ms(3))], pos, kappa)
            for r in got:
                assert r["role"] + r["rate"] == pytest.approx(r["score_delta"], abs=1e-9)


def test_risers_role_vs_rate_cases():
    starter = _pl("s", "MID", [_m(0, 0)] * 5, [_m(90, 0.3)] * 3)       # bench -> starter
    r = stats.risers([starter], "MID")[0]
    assert r["role"] == pytest.approx(r["score_delta"]) and r["rate"] == pytest.approx(0)
    better = _pl("b", "MID", [_m(90, 0.2)] * 5, [_m(90, 0.5)] * 3)     # same minutes, more xGI
    r = stats.risers([better], "MID")[0]
    assert r["role"] == pytest.approx(0) and r["rate"] == pytest.approx(0.3)
    d = _pl("d", "DEF", [_m(0, xgc=0)] * 5, [_m(90, xgc=1.0)] * 3)     # DEF bench -> starter
    r = stats.risers([d], "DEF")[0]
    assert r["role"] == pytest.approx(r["score_delta"]) and r["rate"] == pytest.approx(0)
    d2 = _pl("d2", "DEF", [_m(90, xgc=2.0)] * 5, [_m(90, xgc=0.5)] * 3)  # same minutes, better defence
    r = stats.risers([d2], "DEF")[0]
    assert r["role"] == pytest.approx(0) and r["rate"] > 0


def test_risers_injury_badge_needs_two_consecutive_flagged_misses():
    def missed(status):
        return {**_m(0, 0), "status": status}
    ok = [_m(90, 0.2)]
    win = [_m(90, 0.2)] * 3

    def run(name, seq):
        return _pl(name, "MID", ok * 2 + seq, win)
    pl = [
        # Emegha: one flagged miss, 8 with no snapshot, then a cameo
        run("emegha", [missed("i")] + [missed(None)] * 8 + [_m(20, 0.0)]),
        run("two", [missed("i"), missed("s")]),
        run("gap", [missed("i"), missed("a"), missed("i")]),
        run("played", [missed("i"), _m(30, 0.0), missed("i")]),
        run("benched", [missed("a")] * 2),
    ]
    got = {r["name"]: r for r in stats.risers(pl, "MID")}
    assert (got["emegha"]["injury_run"], got["emegha"]["back_from_injury"]) == (1, False)
    assert (got["two"]["injury_run"], got["two"]["back_from_injury"]) == (2, True)
    assert not got["gap"]["back_from_injury"] and got["gap"]["injury_run"] == 1
    assert not got["played"]["back_from_injury"]
    assert not got["benched"]["back_from_injury"] and got["benched"]["injury_run"] == 0
    # marker only: ranking unaffected
    assert got["two"]["score_delta"] == pytest.approx(got["benched"]["score_delta"])


def test_risers_per90_needs_120_minutes_and_values_are_right():
    # 1.55 xGI in 198 minutes -> 0.70 per 90; baseline 120 min -> exactly enough
    mid = _pl("mid", "MID", [_m(30, 0.4)] * 4 + [_m(0, 0)], [_m(66, 1.55 / 3)] * 3)
    r = stats.risers([mid], "MID")[0]
    assert r["xgi90_base"] == pytest.approx(1.6 / 120 * 90)
    assert round(r["xgi90_win"], 2) == 0.70
    m_ok = _pl("m", "MID", [_m(40, 0.4)] * 4, [_m(40, 0.5)] * 3)                  # 120 min
    m_lo = _pl("m2", "MID", [_m(40, 0.4)] * 4, [_m(40, 0.5)] * 2 + [_m(39, 0.5)])  # 119 min
    got = {r["name"]: r for r in stats.risers([m_ok, m_lo], "MID")}
    assert got["m"]["xgi90_win"] is not None and got["m2"]["xgi90_win"] is None
    d_ok = _pl("d", "DEF", [_m(30, 0, xgc=1.0)] * 4, [_m(40, 0, xgc=1.0)] * 3)    # 120 min
    d_lo = _pl("d2", "DEF", [_m(30, 0, xgc=1.0)] * 4, [_m(40, 0, xgc=1.0)] * 2 + [_m(39, 0, xgc=1.0)])
    got = {r["name"]: r for r in stats.risers([d_ok, d_lo], "DEF")}
    assert got["d"]["xgc90_win"] is not None and got["d2"]["xgc90_win"] is None
    assert got["d"]["xgc90_base"] is not None          # exactly 120 baseline minutes


def test_risers_midpoint_split_values_and_symmetry():
    # MID: s 0.5 -> 1.0, r 0.2 -> 0.6 per 90. Role = 0.5*(0.4) = 0.2, Rate = 0.4*(0.75) = 0.3.
    a = [_m(45, 0.1)] * 4
    b = [_m(90, 0.6)] * 3
    r = stats.risers([_pl("x", "MID", a, b)], "MID")[0]
    assert r["role"] == pytest.approx(0.2) and r["rate"] == pytest.approx(0.3)
    # Swapping window and baseline (homogeneous periods, so per-match shares are
    # identical whatever the period length) flips the sign of both terms.
    swapped = stats.risers([_pl("y", "MID", [_m(90, 0.6)] * 4, [_m(45, 0.1)] * 3)], "MID")[0]
    assert swapped["role"] == pytest.approx(-r["role"]) and swapped["rate"] == pytest.approx(-r["rate"])
    # DEF: s60 0.5 (2 of 4 full) -> 1.0; p = exp(-2) -> exp(-0.5).
    base = [_m(90, xgc=2.0), _m(90, xgc=2.0), _m(0, xgc=0), _m(0, xgc=0)]
    win = [_m(90, xgc=0.5)] * 3
    d = stats.risers([_pl("d", "DEF", base, win)], "DEF")[0]
    pb, pw = math.exp(-2.0), math.exp(-0.5)
    assert d["role"] == pytest.approx(4 * 0.5 * (pb + pw) / 2)
    assert d["rate"] == pytest.approx(4 * (pw - pb) * 0.75)
