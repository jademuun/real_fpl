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
