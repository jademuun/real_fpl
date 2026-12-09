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


def test_above_line_by_team_keeps_positive_z_best_first():
    pts = [{"team": "ARS", "z": 0.5, "name": "a"}, {"team": "ARS", "z": 1.5, "name": "b"},
           {"team": "ARS", "z": -0.2, "name": "below"}, {"team": "LIV", "z": 2.0, "name": "c"}]
    got = stats.above_line_by_team(pts, ["ARS", "CHE"])
    assert [p["name"] for p in got["ARS"]] == ["b", "a"]
    assert got["CHE"] == []          # a club with nobody above the line still gets its row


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


def _matches(base, win):
    """(minutes, points, xgi) per club match: `base` earlier ones, then `win`."""
    return list(base) + list(win)


def test_risers_ranks_bench_to_starter_first():
    bench_to_starter = {"name": "riser", "matches": _matches([(0, 0, 0)] * 6, [(90, 6, 0.3)] * 5)}
    steady = {"name": "steady", "matches": _matches([(90, 5, 0.3)] * 6, [(90, 5, 0.3)] * 5)}
    slump = {"name": "slump", "matches": _matches([(90, 6, 0.3)] * 6, [(90, 2, 0.1)] * 5)}
    got = stats.risers([steady, slump, bench_to_starter])
    assert [r["name"] for r in got] == ["riser", "steady", "slump"]
    r = got[0]
    assert r["pts_per_match_delta"] == pytest.approx(6.0)
    assert r["minutes_share_delta"] == pytest.approx(1.0)
    assert r["pts90_delta"] is None and r["xgi90_delta"] is None   # no baseline minutes


def test_risers_per90_when_enough_minutes_and_exclusions():
    up = {"name": "up", "matches": _matches([(90, 2, 0.1)] * 4, [(90, 6, 0.5)] * 5)}
    r = stats.risers([up])[0]
    assert r["pts90_delta"] == pytest.approx(4.0) and r["xgi90_delta"] == pytest.approx(0.4)
    gone = {"name": "gone", "matches": _matches([(90, 5, 0)] * 6, [(0, 0, 0)] * 5)}
    short = {"name": "short", "matches": _matches([(90, 2, 0)] * 3, [(90, 9, 0)] * 5)}
    assert stats.risers([gone, short]) == []     # no minutes lately / baseline too short
