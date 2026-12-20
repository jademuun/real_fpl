"""Walk-forward (task 017): which rows a fit may use, which fit serves which deadline, and the
verdict rules. Pure functions on a small hand-made frame; no database."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from real_fpl.features.model_rows import DC_INPUTS, FEATURES, FEATURES_EX_DC, FEATURES_LAST
from real_fpl.model import walk_forward as wf

SETTINGS = {"v1_params": {"loss": "squared_error", "max_iter": 5, "learning_rate": 0.1},
            "v3_params": {"loss": "poisson", "max_iter": 5, "learning_rate": 0.1},
            "v3_k": 5, "p_iter": 5}
POSITIONS = ["GKP", "DEF", "MID", "FWD"]


def make_rows(season: str, last_gw: int = 9, players: int = 8, seed: int = 0) -> pd.DataFrame:
    """Every player has a row per (decision_gw 2..last_gw, horizon 0..2) as long as the match's
    gameweek is <= last_gw. One fixture per club and gameweek, kickoff a week apart."""
    rng = np.random.default_rng(seed + len(season))
    cols = set(FEATURES) | set(FEATURES_EX_DC) | set(FEATURES_LAST) | set(DC_INPUTS)
    rows = []
    for p in range(players):
        team = p % 4
        for d in range(2, last_gw + 1):
            for h in range(3):
                gw = d + h
                if gw > last_gw:
                    continue
                r = {c: float(rng.normal()) for c in cols}
                r.update(season=season, opta_code=f"p{p}", decision_gw=d, gameweek=gw, horizon=h,
                         fpl_fixture_id=gw * 10 + team, position=POSITIONS[p % 4], was_home=p % 2,
                         kickoff_utc=(pd.Timestamp(f"{season[:4]}-08-01", tz="UTC") + pd.Timedelta(days=7 * gw)).isoformat(),
                         points=int(rng.integers(0, 3)) + (4 if r["minutes_last"] > 0 else 0),
                         actual_minutes=90 if r["minutes_last"] > 0 else 0,
                         minutes_l4=float(rng.integers(0, 91)))
                r["points_ex_dc"] = r["points"]
                r["dc_prior"] = 0.3
                rows.append(r)
    df = pd.DataFrame(rows)
    df["position"] = df["position"].astype("category")
    return df


@pytest.fixture
def df():
    return pd.concat([make_rows("2024-25"), make_rows("2025-26")], ignore_index=True)


def test_fit_at_gw2_has_no_rows_of_its_own_season(df):
    tr = wf.training_rows(df, "2025-26", 2)
    assert set(tr["season"]) == {"2024-25"}
    # and there really is nothing of this season with gameweek < 2 to take
    assert (df[df["season"] == "2025-26"]["gameweek"] >= 2).all()


def test_training_rows_use_gameweek_not_decision_gw(df):
    tr = wf.training_rows(df, "2025-26", 5)
    own = tr[tr["season"] == "2025-26"]
    assert own["gameweek"].max() == 4
    # a row decided at GW3 about GW5 is not yet known at t=5, although decision_gw 3 < 5
    leaky = df[(df["season"] == "2025-26") & (df["decision_gw"] == 3) & (df["gameweek"] == 5)]
    assert len(leaky) and not leaky.index.isin(tr.index).any()


def test_horizon_2_row_enters_only_after_its_match_gameweek(df):
    row = df[(df["season"] == "2025-26") & (df["decision_gw"] == 3) & (df["horizon"] == 2)].iloc[0]
    assert row["gameweek"] == 5
    for t, inside in ((4, False), (5, False), (6, True), (7, True)):
        assert (row.name in wf.training_rows(df, "2025-26", t).index) is inside


def test_double_gameweek_both_matches_enter_together(df):
    extra = df[(df["season"] == "2025-26") & (df["gameweek"] == 5) & (df["opta_code"] == "p0")].copy()
    extra["fpl_fixture_id"] += 1000  # a second match of the same club in GW5
    extra["kickoff_utc"] = (pd.to_datetime(extra["kickoff_utc"]) + pd.Timedelta(days=3)).map(
        lambda x: x.isoformat())
    d = pd.concat([df, extra], ignore_index=True)
    both = d[(d["season"] == "2025-26") & (d["gameweek"] == 5) & (d["opta_code"] == "p0")]
    assert both["fpl_fixture_id"].nunique() == 2
    at5 = wf.training_rows(d, "2025-26", 5)
    at6 = wf.training_rows(d, "2025-26", 6)
    assert not both.index.isin(at5.index).any()
    assert both.index.isin(at6.index).all()


def test_fit_for_every_4_uses_gw6_fit_for_gw6_to_9():
    assert [wf.fit_for(t, "every 4") for t in range(2, 15)] == [2, 2, 2, 2, 6, 6, 6, 6, 10, 10, 10, 10, 14]
    assert [wf.fit_for(t, "frozen") for t in (2, 9, 30)] == [2, 2, 2]
    assert [wf.fit_for(t, "weekly") for t in (2, 9, 30)] == [2, 9, 30]


def test_all_schedules_use_the_same_fit_at_gw2(df):
    season = "2025-26"
    fits = {}
    for s in wf.deadlines(df, season):
        rows = wf.prediction_rows(df, season, s)
        p = rows[wf.KEYS + ["gameweek", "horizon"]].copy()
        for m in wf.MODELS:
            p[m] = float(s)  # each fit stamps its own deadline on its predictions
        fits[s] = p
    frames = {sched: wf.assemble(fits, sched) for sched in wf.SCHEDULES}
    for sched, f in frames.items():
        assert len(f) == len(frames["weekly"])
        assert (f[f["decision_gw"] == 2]["trees_v1"] == 2).all()
    assert (frames["every 4"].query("decision_gw >= 6 and decision_gw <= 9")["trees_v1"] == 6).all()
    assert (frames["frozen"]["trees_v1"] == 2).all()
    assert (frames["weekly"]["trees_v1"] == frames["weekly"]["decision_gw"]).all()


@pytest.mark.parametrize("t", [3, 5])
def test_nothing_from_gameweek_t_on_reaches_a_fit_at_t(df, t):
    """Change the outcomes of every row with gameweek >= t: the training rows and the
    predictions at t must stay identical."""
    season = "2025-26"
    d2 = df.copy()
    late = (d2["season"] == season) & (d2["gameweek"] >= t)
    d2.loc[late, "points"] += 11
    d2.loc[late, "points_ex_dc"] += 11
    d2.loc[late, "actual_minutes"] = 90 - d2.loc[late, "actual_minutes"]
    tr1, tr2 = wf.training_rows(df, season, t), wf.training_rows(d2, season, t)
    pd.testing.assert_frame_equal(tr1, tr2)
    rows1, rows2 = wf.prediction_rows(df, season, t), wf.prediction_rows(d2, season, t)
    p1 = wf.fit_predict(tr1, rows1, SETTINGS)
    p2 = wf.fit_predict(tr2, rows2, SETTINGS)
    pd.testing.assert_frame_equal(p1, p2)
    # sanity: the test can fail, because the outcomes did change
    assert not rows1["points"].equals(rows2["points"])


def test_fit_predict_gives_the_three_models(df):
    t = 4
    tr = wf.training_rows(df, "2025-26", t)
    rows = wf.prediction_rows(df, "2025-26", t)
    p = wf.fit_predict(tr, rows, SETTINGS)
    assert len(p) == len(rows) and p[list(wf.MODELS)].notna().all().all()
    assert not np.allclose(p["trees_v3"], p["trees_v3_without"])  # minutes_last is a real difference


def test_restrict_keeps_2026_27_through_gw15_and_known_rows_only():
    d = pd.concat([make_rows("2024-25", 4), make_rows("2026-27", 19)], ignore_index=True)
    d.loc[0, "points"] = np.nan
    out = wf.restrict(d)
    c = out[out["season"] == "2026-27"]
    assert c["gameweek"].max() == 15 and c["decision_gw"].max() == 15
    assert out["points"].notna().all() and len(out[out["season"] == "2024-25"]) == (d["season"] == "2024-25").sum() - 1


def test_guards_pass_on_good_rows_and_catch_leaks(df):
    tr = wf.training_rows(df, "2025-26", 5)
    wf.check_fit_rows(tr, df, "2025-26", 5)
    with pytest.raises(AssertionError):  # rows of GW5 itself in the fit
        wf.check_fit_rows(pd.concat([tr, df[(df["season"] == "2025-26") & (df["gameweek"] == 5)]]),
                          df, "2025-26", 5)
    with pytest.raises(AssertionError):  # a season that is not earlier
        wf.check_fit_rows(pd.concat([tr, make_rows("2022-23", 3)]), df, "2025-26", 5)


def test_hash_changes_with_a_value_or_a_setting(df):
    tr = wf.training_rows(df, "2025-26", 4)
    rows = wf.prediction_rows(df, "2025-26", 4)
    h = wf.fit_hash(SETTINGS, tr, rows)
    assert h == wf.fit_hash(dict(SETTINGS), tr.copy(), rows.copy())
    changed = tr.copy()
    changed.iloc[0, changed.columns.get_loc("points")] += 1
    assert h != wf.fit_hash(SETTINGS, changed, rows)
    assert h != wf.fit_hash({**SETTINGS, "v3_k": 10}, tr, rows)


@pytest.mark.parametrize("player,match,expected", [
    ((-0.02, 0.02), (-0.03, 0.03), "no real difference"),
    ((-0.01, 0.01), (-0.02, 0.05), "can't tell"),            # one interval leaves +-0.03
    ((-0.20, -0.05), (-0.30, -0.04), "refitting helps"),
    ((-0.20, -0.05), (-0.30, 0.01), "can't tell"),
    ((0.04, 0.20), (0.05, 0.30), "refitting hurts"),
    ((-0.025, -0.001), (-0.028, -0.002), "no real difference"),  # within +-0.03 wins over "below 0"
])
def test_verdict_q1_rule(player, match, expected):
    assert wf.verdict_q1({"player": player, "by_gw": match}) == expected


@pytest.mark.parametrize("player,match,expected", [
    ((-0.2, -0.05), (-0.3, -0.04), "better"),
    ((0.05, 0.2), (0.04, 0.3), "worse"),
    ((-0.2, 0.05), (-0.3, -0.04), "unclear"),
])
def test_verdict_q2_rule(player, match, expected):
    assert wf.verdict_q2({"player": player, "by_gw": match}) == expected
