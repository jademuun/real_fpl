"""Model plumbing: the predictions hand-off and the scoring functions.

Training itself is not unit-tested on real data (that's what the validation
report is for); these pin the parts whose mistakes would be silent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from real_fpl import db
from real_fpl.model import availability
from real_fpl.model import train
from real_fpl.model.evaluate import bootstrap_mse_diff, calibration, calibration_bins, groups, regular, log_loss, metrics, poisson_deviance
from real_fpl.model.predictions import write_predictions
from real_fpl.web import queries

S = "2099-00"


@pytest.fixture
def conn(dsn):
    c = db.connect(dsn)
    db.init_db(c)
    # Team 1: GW5 once, GW6 blank, GW7 twice.
    db.upsert(c, "fixtures", [
        {"season": S, "fpl_fixture_id": i, "gameweek": gw, "team_h": 1, "team_a": a}
        for i, gw, a in [(51, 5, 2), (61, 6, 3), (71, 7, 4), (72, 7, 2)]
    ], key=("season", "fpl_fixture_id"))
    return c


ROWS = [(S, "p1", 5, 51, 5, 0, 2.25), (S, "p1", 5, 71, 7, 2, 1.5), (S, "p1", 5, 72, 7, 2, 3.0)]


def gw_rows(conn, version="m"):
    return [tuple(r) for r in conn.execute(
        "SELECT gameweek, pred_points, n_fixtures FROM predictions_gw "
        "WHERE opta_code='p1' AND model_version=%s ORDER BY gameweek", (version,))]


def test_gameweek_view_shows_blank_as_zero_and_sums_doubles(conn):
    write_predictions(conn, "m", ROWS)
    assert gw_rows(conn) == [(5, 2.25, 1), (6, 0.0, 0), (7, 4.5, 2)]


def test_rewrite_replaces_that_deadline_only(conn):
    write_predictions(conn, "m", ROWS)
    write_predictions(conn, "m", [(S, "p1", 4, 51, 5, 1, 9.0)])            # older deadline kept
    write_predictions(conn, "m", [(S, "p1", 5, 51, 5, 0, 1.0)])            # GW5 deadline replaced
    n = conn.execute("SELECT decision_gw, COUNT(*) FROM predictions GROUP BY 1 ORDER BY 1").fetchall()
    assert [tuple(r) for r in n] == [(4, 1), (5, 1)]


def test_versions_coexist_and_full_precision_is_kept(conn):
    write_predictions(conn, "a", ROWS)
    write_predictions(conn, "b", [(S, "p1", 5, 51, 5, 0, 1.23456789)])
    assert conn.execute("SELECT COUNT(DISTINCT model_version) FROM predictions").fetchone()[0] == 2
    assert conn.execute("SELECT pred_points FROM predictions WHERE model_version='b'"
                        ).fetchone()[0] == pytest.approx(1.23456789)


def test_squared_error_prefers_the_mean_and_mae_the_median():
    """LEARNING §22 as a test: 0 x6, 2 x2, 10 x2 -> mean 2.4, median 0."""
    y = np.array([0] * 6 + [2] * 2 + [10] * 2, dtype=float)
    at = lambda c: metrics(y, np.full_like(y, c))  # noqa: E731
    assert at(2.4)["rmse"] < at(0)["rmse"] and at(2.4)["rmse"] < at(3)["rmse"]
    assert at(0)["mae"] < at(2.4)["mae"]


def test_poisson_deviance_is_zero_for_a_perfect_prediction():
    y = np.array([0.0, 1.0, 4.0])
    assert poisson_deviance(y, y) == pytest.approx(0.0, abs=1e-5)
    assert poisson_deviance(y, y + 1) > 0


def test_report_groups_use_only_features():
    """Grouping by the outcome ("did he play?") would leak the answer into the report."""
    df = pd.DataFrame({"minutes_l4": [90, 0], "horizon": [0, 1], "position": ["DEF", "FWD"],
                       "points": [6, 0], "actual_minutes": [90, 0]})
    for mask in groups(df.drop(columns=["points", "actual_minutes"])).values():
        assert len(mask) == 2


# --- FPL's injury flag (model/availability.py) ---------------------------------

def snap(conn, ts, gw, chance, code="p1"):
    db.append(conn, "player_snapshots", [{
        "snapshot_ts": ts, "season": S, "gameweek": gw, "opta_code": code,
        "chance_of_playing_next_round": chance}])


def test_flag_comes_from_the_newest_snapshot_before_the_deadline(conn):
    """A snapshot's gameweek is FPL's *current* one, which moves on at each
    deadline. So GW5's deadline may use gameweek-4 snapshots only: a gameweek-5
    snapshot was taken after the deadline, and using it would leak the future."""
    snap(conn, "2099-01-01T08:00:00Z", 4, 25)    # older, before the deadline
    snap(conn, "2099-01-02T08:00:00Z", 4, 75)    # newest before the deadline: this one
    snap(conn, "2099-01-03T08:00:00Z", 5, 0)     # after the GW5 deadline: never for t=5
    c = availability.chances(conn).set_index("decision_gw")["chance_next"]
    assert c[5] == 75
    assert c[6] == 0     # the gameweek-5 snapshot is the one for the *next* deadline


def test_the_newest_snapshot_counts_even_if_the_player_is_missing_from_it(conn):
    """The latest snapshot is chosen per deadline, not per player: a player
    absent from it (e.g. left FPL) must not fall back to an older, stale flag."""
    snap(conn, "2099-01-01T08:00:00Z", 4, 0, code="p1")
    snap(conn, "2099-01-02T08:00:00Z", 4, None, code="p2")
    c = availability.chances(conn)
    assert set(c.opta_code) == {"p2"}


def test_flag_factor():
    chance = pd.Series([0, 75, None, 0, 0, None])
    horizon = pd.Series([0, 0, 0, 1, 2, 2])
    status = pd.Series(["i", "d", "a", "i", "u", None])
    nodate = pd.Series([pd.NaT] * 6)
    f = list(availability.factor(chance, horizon, status, nodate, pd.Series([None] * 6)))
    assert f[:3] == [0.0, 0.75, 1.0]   # next match: scaled; NULL = no concern, not 0%
    assert f[3] == 1.0                 # injured, a week out: may be back, left alone
    assert f[4] == 0.0                 # unavailable (left the club): every horizon
    assert f[5] == 1.0                 # no snapshot for this deadline: unchanged


def test_cap_never_exceeds_chance_where_flag_applies_and_leaves_others():
    p = pd.Series([0.9, 0.3, 0.9, 0.9, 0.9, 0.5])
    chance = pd.Series([50, 75, None, 0, 0, 100])
    horizon = pd.Series([0, 0, 0, 1, 2, 0])
    status = pd.Series(["d", "d", "a", "i", "u", "a"])
    nodate = pd.Series([pd.NaT] * 6)
    c = list(availability.cap(p, chance, horizon, status, nodate, pd.Series([None] * 6)))
    assert c == [0.5, 0.3, 0.9, 0.9, 0.0, 0.5]   # min where applied; 0.3 already below 0.75


def test_dated_flag_covers_every_match_before_the_date():
    """Task 009, worked by hand. Return date 16 Jan; three rows of one player at horizons 0-2:
    kickoffs 10 Jan and 14 Jan are before it (zeroed), 18 Jan after it (left alone)."""
    until = pd.Series([pd.Timestamp("2027-01-16", tz="UTC")] * 3)
    kick = pd.Series(["2027-01-10T15:00:00Z", "2027-01-14T15:00:00Z", "2027-01-18T15:00:00Z"])
    horizon = pd.Series([0, 1, 2])
    status = pd.Series(["i", "i", "i"])
    # chance NULL + a date = out; the row after the date is unchanged (1.0)
    assert list(availability.factor(pd.Series([None] * 3), horizon, status, until, kick)) == [0, 0, 1]
    # a chance number is used as is inside the cover: 50% -> 0.5 at horizons 0 and 1
    assert list(availability.factor(pd.Series([50.0] * 3), horizon, status, until, kick)) == [.5, .5, 1]
    # horizon 0 always uses the flag, even after the date
    late = pd.Series(["2027-01-20T15:00:00Z"] * 3)
    assert list(availability.factor(pd.Series([0.0] * 3), horizon, status, until, late)) == [0, 1, 1]
    # no kickoff: not covered by the date
    assert list(availability.factor(pd.Series([0.0] * 3), horizon, status, until,
                                    pd.Series([None] * 3))) == [0, 1, 1]
    # status 'u' is unchanged: every horizon
    u = pd.Series(["u"] * 3)
    assert list(availability.factor(pd.Series([0.0] * 3), horizon, u, until, late)) == [0, 0, 0]
    # an undated flag still applies at horizon 0 only, and NULL chance there stays 1
    nodate = pd.Series([pd.NaT] * 3)
    assert list(availability.factor(pd.Series([0.0, 0, 0]), horizon, status, nodate, kick)) == [0, 1, 1]
    assert list(availability.factor(pd.Series([None] * 3), horizon, status, nodate, kick)) == [1, 1, 1]
    # the cap follows the same applicability
    p = pd.Series([0.9, 0.9, 0.9])
    assert list(availability.cap(p, pd.Series([None] * 3), horizon, status, until, kick)) == [0, 0, .9]


def test_attach_reads_the_date_from_the_snapshot_news(conn):
    db.append(conn, "player_snapshots", [{
        "snapshot_ts": "2099-12-28T08:00:00Z", "season": S, "gameweek": 4, "opta_code": "p1",
        "status": "s", "news": "Suspended until 2 Jan",
        "chance_of_playing_next_round": 0}])
    rows = pd.DataFrame({"season": [S], "decision_gw": [5], "opta_code": ["p1"]})
    out = availability.attach(rows, conn)
    assert out["out_until"][0] == pd.Timestamp("2100-01-02", tz="UTC")


def test_two_part_is_p_times_s_and_non_negative():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({c: rng.normal(size=n) for c in train.FEATURES if c != "position"})
    df["position"] = pd.Series(rng.choice(["GKP", "DEF", "MID", "FWD"], n)).astype("category")
    df["actual_minutes"] = np.where(df[train.FEATURES[0]] > 0, 90, 0)
    df["points"] = np.where(df["actual_minutes"] > 0, rng.integers(-2, 10, n), 0)
    pm = train.fit_played(df, 20)
    p = train.predict_played(pm, df)
    assert ((p >= 0) & (p <= 1)).all()
    s_model = train.fit_if_played(df, {"loss": "squared_error", "max_iter": 20, "learning_rate": 0.05})
    out = train.two_part(p, s_model, df)
    assert (out >= 0).all()
    assert np.allclose(out, p * train.predict(s_model, df))


def test_dc_rate_mixes_his_record_with_his_positions():
    df = pd.DataFrame({"dc_hits": [0, 1, 20, 0], "dc_chances": [0, 1, 30, 0],
                       "dc_prior": [0.2, 0.2, 0.2, np.nan]})
    r = train.dc_rate(df, 10)
    assert r[0] == pytest.approx(0.2)            # no appearances: exactly the position's share
    assert r[1] == pytest.approx(3 / 11)         # one lucky match is not 100%
    assert r[2] == pytest.approx(22 / 40)        # many matches: mostly his own 67%
    assert r[3] == 0.0                           # GKP, or a season without the stat


def test_v2_adds_dc_points_only_for_matches_he_plays():
    base, p, rate = pd.Series([3.0, 3.0]), pd.Series([0.5, 0.0]), pd.Series([0.4, 0.4])
    assert train.trees_dc(base, p, rate).tolist() == pytest.approx([3.4, 3.0])
    assert train.two_part_dc(base, p, rate).tolist() == pytest.approx([1.9, 0.0])
    no_dc = pd.Series([0.0, 0.0])                # a goalkeeper: nothing is added
    assert train.trees_dc(base, p, no_dc).tolist() == base.tolist()


def test_v2_model_never_reads_dc_points():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(size=200) for c in train.FEATURES_EX_DC if c != "position"})
    df["position"] = pd.Series(rng.choice(["DEF", "MID"], 200)).astype("category")
    df["points_ex_dc"] = rng.integers(0, 10, 200)   # no "points" column: reading it would crash
    m = train.fit_ex_dc(df, {"loss": "poisson", "max_iter": 5, "learning_rate": 0.05})
    assert not {"points_pm", "points_l4", "dc_hit_rate"} & set(m.feature_names_in_)
    assert {"points_ex_dc_pm", "points_ex_dc_l4"} <= set(m.feature_names_in_)


def test_extra_columns_reach_every_fitted_part_and_default_to_none():
    """Task 003b: a variant's columns go into the trees, S and P; `train` passes none."""
    rng = np.random.default_rng(0)
    n = 300
    cols = set(train.FEATURES) | set(train.FEATURES_EX_DC) | {"minutes_last"}
    df = pd.DataFrame({c: rng.normal(size=n) for c in cols if c != "position"})
    df["position"] = pd.Series(rng.choice(["DEF", "MID"], n)).astype("category")
    df["points_ex_dc"] = df["points"] = rng.integers(0, 10, n)
    df["actual_minutes"] = np.where(df["minutes_pm"] > 0, 90, 0)
    params = {"loss": "squared_error", "max_iter": 5, "learning_rate": 0.05}
    extra = ("minutes_last",)
    played = df[df["actual_minutes"] > 0]
    for m in (train.fit_ex_dc(df, params, extra), train.fit_if_played(played, params, extra),
              train.fit_played(df, 5, extra)):
        assert set(extra) <= set(m.feature_names_in_)
    assert list(train.fit_ex_dc(df, params).feature_names_in_) == [
        c for c in train.FEATURES_EX_DC]
    for m in (train.fit_if_played(played, params), train.fit_played(df, 5)):
        assert not set(extra) & set(m.feature_names_in_)


def test_v3_if_plays_is_the_s_that_makes_two_part_p_times_s():
    """Task 003b: P = pred_points / pred_points_if_plays needs the same S in the prediction."""
    rng = np.random.default_rng(1)
    n = 300
    cols = set(train.FEATURES_EX_DC) | set(train.FEATURES) | set(train.FEATURES_LAST)
    df = pd.DataFrame({c: rng.normal(size=n) for c in cols if c != "position"})
    df["position"] = pd.Series(rng.choice(["DEF", "MID"], n)).astype("category")
    df["points_ex_dc"] = df["points"] = rng.integers(0, 10, n)
    df["actual_minutes"] = np.where(df["minutes_pm"] > 0, 90, 0)
    df["dc_hits"], df["dc_chances"], df["dc_prior"] = 1.0, 3.0, 0.3
    params = {"loss": "squared_error", "max_iter": 5, "learning_rate": 0.05}
    chosen = {train.TREES_V3: {"params": params, "k": 5}, train.TWO_PART_V3: {"params": params, "k": 10}}
    p = pd.Series(rng.uniform(0, 1, n), index=df.index)
    preds, s_if = train.predict_dc(df, df, p, chosen, train.V3_EXTRA)
    assert set(preds) == {train.TREES_V3, train.TWO_PART_V3}
    assert np.allclose(preds[train.TWO_PART_V3], p * s_if)


def test_log_loss_and_calibration():
    y = np.array([1, 0, 1, 0])
    assert log_loss(y, np.array([0.5] * 4)) == pytest.approx(np.log(2))
    t = calibration(np.tile(y, 5), np.linspace(0.05, 0.95, 20), buckets=10)
    assert len(t) == 10 and t["n"].sum() == 20


def test_calibration_bins_edges_and_empty_bins():
    y = np.array([1, 0, 1, 1, 0])
    p = np.array([0.5, 0.7, 0.7, 1.0, 0.2])
    t = calibration_bins(y, p, edges=(0.0, 0.5, 0.7, 1.0))
    assert list(t["n"]) == [1, 1, 3]            # lower edge inclusive, so 0.5 and 0.7 move up
    assert t.loc[2, "actual"] == pytest.approx(2 / 3)   # the last bin includes P == 1.0
    assert t.loc[0, "mean_pred"] == pytest.approx(0.2)
    e = calibration_bins(y, p, edges=(0.0, 0.1, 1.0))   # nothing in 0-0.1
    assert e.loc[0, "n"] == 0 and np.isnan(e.loc[0, "mean_pred"]) and np.isnan(e.loc[0, "actual"])
    assert len(e) == 2


def test_regular_mask_uses_features_only():
    df = pd.DataFrame({"minutes_l4": [80, 80, 70, 90], "start_rate": [0.85, 0.7, 0.9, 0.96],
                       "actual_minutes": [0, 90, 90, 0], "points": [0, 5, 5, 0]})
    assert list(regular(df)) == [True, False, False, True]
    assert list(regular(df, strict=True)) == [False, False, False, True]
    # the outcome columns play no part: changing them changes nothing
    assert list(regular(df.assign(actual_minutes=90, points=9))) == list(regular(df))


# --- task 010: points if he plays (S) ---------------------------------------

def test_if_plays_sums_over_double_gw_and_is_null_for_blank_and_missing(conn):
    s_rows = [r + (v,) for r, v in zip(ROWS, (4.0, 2.0, 3.0))]
    write_predictions(conn, "two", s_rows)
    write_predictions(conn, "plain", ROWS)           # no S: stored as NULL
    q = ("SELECT gameweek, pred_points_if_plays FROM predictions_gw "
         "WHERE opta_code='p1' AND model_version=%s ORDER BY gameweek")
    assert [tuple(r) for r in conn.execute(q, ("two",))] == [(5, 4.0), (6, None), (7, 5.0)]
    assert [r[1] for r in conn.execute(q, ("plain",))] == [None, None, None]


def test_ensure_schema_adds_the_column_to_an_old_table_and_is_idempotent(dsn):
    from real_fpl.model.predictions import ensure_schema
    c = db.connect(dsn)
    db.init_db(c)
    c.execute("""
        CREATE TABLE predictions (
            season TEXT NOT NULL, opta_code TEXT NOT NULL, decision_gw INTEGER NOT NULL,
            fpl_fixture_id INTEGER NOT NULL, gameweek INTEGER NOT NULL, horizon INTEGER NOT NULL,
            pred_points REAL NOT NULL, model_version TEXT NOT NULL, created_at TEXT NOT NULL,
            PRIMARY KEY (season, opta_code, decision_gw, fpl_fixture_id, model_version));
        INSERT INTO predictions VALUES ('2099-00','p1',5,51,5,0,2.0,'old','t');
    """)
    ensure_schema(c)
    ensure_schema(c)
    assert [tuple(r) for r in c.execute(
        "SELECT pred_points, pred_points_if_plays FROM predictions")] == [(2.0, None)]
    c.execute("SELECT pred_points_if_plays FROM predictions_gw").fetchall()  # view has the column


def test_load_leaves_out_seasons_outside_split_unless_asked(dsn):
    c = db.connect(dsn)
    db.init_db(c)
    c.execute("""CREATE TABLE model_rows (season TEXT, opta_code TEXT, decision_gw INTEGER,
                 fpl_fixture_id INTEGER, position TEXT)""")
    for season in ("2022-23", "2024-25", "2026-27"):
        c.execute("INSERT INTO model_rows VALUES (%s, 'p1', 5, 1, 'MID')", (season,))
    assert set(train.load(c)["season"]) == {"2024-25", "2026-27"}
    assert set(train.load(c, seasons=("2022-23",))["season"]) == {"2022-23"}


def _bootstrap_case():
    # Two players with 50 rows each. "new" is worse than "base" for A (error 1 vs 0) and
    # better for B (0 vs 1): per-row differences are +1 and -1.
    players = np.array(["A"] * 50 + ["B"] * 50)
    y = np.zeros(100)
    p_new = np.where(players == "A", 1.0, 0.0)
    p_base = np.where(players == "A", 0.0, 1.0)
    return players, y, p_new, p_base


def test_bootstrap_resamples_players_not_rows():
    players, y, p_new, p_base = _bootstrap_case()
    diff, lo, hi = bootstrap_mse_diff(players, y, p_new, p_base)
    assert diff == 0.0
    # Resampling players can draw "only A" (+1) or "only B" (-1); resampling the 100 rows
    # would give an interval of roughly +-0.4 around 0, never reaching the extremes.
    assert lo == -1.0 and hi == 1.0


def test_bootstrap_is_reproducible_and_seed_dependent():
    rng = np.random.default_rng(1)
    players = rng.integers(0, 30, 300)
    y = rng.poisson(1.0, 300).astype(float)
    a, b = rng.normal(1, 0.3, 300), rng.normal(1, 0.3, 300)
    assert bootstrap_mse_diff(players, y, a, b) == bootstrap_mse_diff(players, y, a, b)
    assert bootstrap_mse_diff(players, y, a, b, seed=1) != bootstrap_mse_diff(players, y, a, b, seed=2)


def test_bootstrap_of_a_model_against_itself_is_exactly_zero():
    rng = np.random.default_rng(2)
    players = rng.integers(0, 30, 300)
    y = rng.poisson(1.0, 300).astype(float)
    p = rng.normal(1, 0.3, 300)
    assert bootstrap_mse_diff(players, y, p, p) == (0.0, 0.0, 0.0)


def test_bootstrap_by_player_gives_the_numbers_it_gave_before_clusters_were_generalised():
    """Task 005 renamed the first argument to `clusters`. These numbers come from the version
    before the rename (same seed, same data): the player bootstrap must not have moved."""
    rng = np.random.default_rng(7)
    players = rng.integers(0, 40, 500)
    y = rng.poisson(1.2, 500).astype(float)
    a, b = rng.normal(1, 0.4, 500), rng.normal(1, 0.4, 500)
    got = bootstrap_mse_diff(players, y, a, b)
    assert got == pytest.approx((0.03933690304999111, -0.08209958313152575, 0.15494919554420636),
                                abs=1e-12)
    assert bootstrap_mse_diff(clusters=players, y=y, p_new=a, p_base=b) == got


def test_bootstrap_by_match_is_wider_when_rows_of_one_match_move_together():
    """Rows in one match share their error (as the ratings columns do): clustering by match must
    see that, a by-player or per-row view would not."""
    rng = np.random.default_rng(3)
    n_matches, per = 60, 20
    match = np.repeat(np.arange(n_matches), per)
    player = rng.integers(0, 400, n_matches * per)        # unrelated to the match
    shift = np.repeat(rng.normal(0, 1, n_matches), per)    # the whole match is off together
    y = np.zeros(n_matches * per)
    p_new, p_base = shift, np.zeros(n_matches * per)
    _, lo_p, hi_p = bootstrap_mse_diff(player, y, p_new, p_base)
    _, lo_m, hi_m = bootstrap_mse_diff(match, y, p_new, p_base)
    assert (hi_m - lo_m) > 1.5 * (hi_p - lo_p)


# --- task 003c: the UI shows v3 ---------------------------------------------

def test_write_order_puts_the_shown_version_last():
    outputs = {train.SHOWN_VERSION: 1, train.AVAIL_VERSION: 2, "a": 3}
    order = train.write_order(outputs)
    assert order[-1] == train.SHOWN_VERSION and sorted(order) == sorted(outputs)
    assert train.write_order({train.SHOWN_VERSION: 1, "a": 2, "b": 3}) == ["a", "b", train.SHOWN_VERSION]


def test_shown_version_and_if_plays_version_are_the_same_family():
    # Since 003d the main points, "if he plays" and P come from one model (docs/contracts.md), so
    # expected points = P x S. Switch one constant without the other and this fails. To go back
    # to the trees (templates then say "not a factor"), this has to allow that pair again.
    assert train.SHOWN_VERSION == queries.IF_PLAYS_VERSION


def test_the_app_reads_the_shown_pair_after_a_write_in_write_order(conn):
    # One row per version, written the way train.run writes them: the newest created_at must
    # be the shown version, and S must come from the matching two-part version.
    outputs = {train.AVAIL_VERSION: 1.0, train.TWO_PART_AVAIL_VERSION: 2.0,
               train.TREES_V3_AVAIL: 3.0, train.TWO_PART_V3_AVAIL: 4.0}
    s_for = {train.TWO_PART_AVAIL_VERSION: 7.0, train.TWO_PART_V3_AVAIL: 8.0}
    for i, version in enumerate(train.write_order(outputs)):
        row = (S, "p1", 5, 51, 5, 0, outputs[version]) + ((s_for[version],) if version in s_for else ())
        write_predictions(conn, version, [row], f"2099-01-01T00:00:0{i}+00:00")
    assert queries.live_predictions(conn, S)["model_version"] == train.SHOWN_VERSION
    assert queries.if_plays_by_gw(conn, S, 5) == {("p1", 5): s_for[queries.IF_PLAYS_VERSION]}
