"""Train, compare on the validation season, test once, then predict live.

The sequence, and why each step uses the seasons it does:
  1. Tune on train (2024-25) -> score on validate (2025-26). Every choice
     (loss, size) is made here.
  2. Refit the chosen setup on train + validate -> score on test (2026-27,
     finished matches). Looked at once: it's the honest estimate of how the
     model does on a season it has never seen.
  3. Refit on everything with a known answer -> predict the live deadline and
     write to `predictions` in `write_order` (every other version first,
     SHOWN_VERSION last, so it is the newest model_version: the UI shows the newest).
"""

from __future__ import annotations

import psycopg
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ..config import load_config
from ..db import read_df
from ..features.model_rows import DC_POINTS, FEATURES, FEATURES_EX_DC, FEATURES_LAST
from . import availability
from .evaluate import SPLIT, calibration, log_loss, p_report, report
from .predictions import write_predictions

TREES_VERSION = "trees_v1"
# The trees with FPL's injury flag applied on top (availability.py); v1 is still written
# alongside the shown version, to compare and to switch back.
AVAIL_VERSION = "trees_v1_avail"
# Two-part model: P(plays) x points-if-played. Rows with 0 minutes score exactly
# 0, so E[points] = P(played) x E[points | played] with no approximation.
TWO_PART_VERSION = "two_part_v1"
TWO_PART_AVAIL_VERSION = "two_part_v1_avail"  # P x chance/100 (same rule as trees)
TWO_PART_CAP_VERSION = "two_part_v1_cap"      # min(P, chance/100); test report only
# v2 (task 004): predict points without defensive-contribution (DC) points, then add expected
# DC points from a formula. DC points began in 2025-26, so 2024-25 teaches v1 a points level
# that no longer exists, and defenders came out too low.
# v3 (task 003b) is v2 plus `minutes_last` in every fitted part (the trees, S and P). v2 is no
# longer written (rows already stored stay); v1 keeps its own P and S without the column.
V3_EXTRA = FEATURES_LAST
TREES_V3 = "trees_v3"
TREES_V3_AVAIL = "trees_v3_avail"
TWO_PART_V3 = "two_part_v3"
TWO_PART_V3_AVAIL = "two_part_v3_avail"

# The version the UI shows (task 003d). It must be written last: the UI shows the newest
# model_version. web/queries.IF_PLAYS_VERSION (S and P) is the same version, so expected points =
# P x S always; a test checks it. To switch back to the v3 trees (003c): set this to
# TREES_V3_AVAIL and run train; the test then has to allow that pair again and the UI texts say
# "not a factor". To switch back to v1: set this to AVAIL_VERSION, set IF_PLAYS_VERSION to
# "two_part_v1_avail", and run train.
SHOWN_VERSION = TWO_PART_V3_AVAIL


def write_order(outputs: dict) -> list[str]:
    """Versions in the order to write them: every other one first, SHOWN_VERSION last."""
    return [v for v in outputs if v != SHOWN_VERSION] + [SHOWN_VERSION]
# How many "average matches for his position" a player's own DC record is mixed with.
DC_KS = (5, 10, 20)
P_ITERS = (200, 500)

# A deliberately small grid: two losses (the decision from LEARNING §23) and
# two sizes. Bigger searches come once the first version is understood.
GRID = [
    {"loss": loss, "max_iter": n, "learning_rate": 0.05}
    for loss in ("squared_error", "poisson")
    for n in (200, 500)
]


@dataclass
class Result:
    validation: pd.DataFrame
    test: pd.DataFrame
    chosen: dict
    written: dict[str, int]
    # Classifier quality, because P is multiplied into every prediction:
    # {"validation"|"test": {"log_loss": float, "table": DataFrame}}
    calibration: dict | None = None
    # v3's choices: {"trees_v3"|"two_part_v3": {"params": dict, "k": int}}, and the
    # validation RMSE of every combination they were chosen from.
    chosen_v3: dict | None = None
    v3_grid: pd.DataFrame | None = None
    # P of v3 (with minutes_last) next to `calibration`, which is v1's P:
    # {"validation"|"test": {"log_loss": float, "p_iter": int}}
    p_v3: dict | None = None


def load(conn: psycopg.Connection, seasons: tuple[str, ...] | None = None) -> pd.DataFrame:
    """model_rows for `seasons`; None means the seasons in SPLIT only.

    model_rows also holds older seasons (task 015) that no model is trained on yet;
    without this filter, train would silently refit the live model on them.
    """
    if seasons is None:
        seasons = tuple(s for group in SPLIT.values() for s in group)
    # Sorted by the primary key: without an ORDER BY a table scan returns rows in whatever
    # order the engine likes, and row order can change the trees.
    df = read_df(conn, "SELECT * FROM model_rows WHERE season = ANY(%s) "
                       "ORDER BY season, opta_code, decision_gw, fpl_fixture_id",
                 (list(seasons),))
    # Trees treat a category as a set of labels, not a number (DEF isn't "2").
    df["position"] = df["position"].astype("category")
    # chance_next rides along for the injury rule; it's not in FEATURES, so no
    # model trains on it.
    return availability.attach(df, conn)


def with_flag(df: pd.DataFrame, p: pd.Series) -> pd.Series:
    return p * availability.factor(df["chance_next"], df["horizon"], df["flag_status"],
                                   df["out_until"], df["kickoff_utc"])


def baselines(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {"baseline_season": df["points_pm"], "baseline_last4": df["points_l4"]}


def fit(df: pd.DataFrame, params: dict, target: str = "points",
        features: tuple[str, ...] = FEATURES) -> HistGradientBoostingRegressor:
    y = df[target].astype(float)
    if params["loss"] == "poisson":
        # Poisson can't take negative targets; the rare negative match (red
        # card, own goals; min -5) counts as 0 for this loss only.
        y = y.clip(lower=0)
    # A column with no values in the training seasons can teach nothing, and
    # scikit-learn crashes on it rather than skipping it. dc_hit_rate is the
    # real case: the defensive-contribution rule began in 2025-26, so a model
    # trained on 2024-25 alone can't use it; one trained on later seasons can.
    cols = [c for c in features if df[c].notna().any()]
    model = HistGradientBoostingRegressor(
        **params,
        categorical_features="from_dtype",
        # early_stopping would hold out a *random* slice of rows, the leak the
        # season split exists to avoid; the size is chosen on validation instead.
        early_stopping=False,
        random_state=0,
    )
    return model.fit(df[cols], y)


def predict(model: HistGradientBoostingRegressor, df: pd.DataFrame) -> pd.Series:
    # Expected points below 0 aren't meaningful; squared-error trees can dip
    # slightly under for no-hopers.
    cols = list(model.feature_names_in_)  # exactly the columns it was trained on
    return pd.Series(np.clip(model.predict(df[cols]), 0, None), index=df.index)


def usable(df: pd.DataFrame, extra: tuple[str, ...] = ()) -> list[str]:
    """FEATURES (plus `extra`) with at least one value (see the note in `fit`)."""
    return [c for c in FEATURES + tuple(extra) if df[c].notna().any()]


def fit_played(df: pd.DataFrame, max_iter: int,
               extra: tuple[str, ...] = ()) -> HistGradientBoostingClassifier:
    """P(plays): did he get any minutes? `actual_minutes` is the target side, so
    it only builds the label here and is never a feature. `extra`: more columns, for
    experiments (task 003b); none in `train`."""
    model = HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.05, max_iter=max_iter,
        categorical_features="from_dtype", early_stopping=False, random_state=0)
    return model.fit(df[usable(df, extra)], (df["actual_minutes"] > 0).astype(int))


def predict_played(model: HistGradientBoostingClassifier, df: pd.DataFrame) -> pd.Series:
    cols = list(model.feature_names_in_)
    return pd.Series(model.predict_proba(df[cols])[:, 1], index=df.index)


def fit_if_played(df: pd.DataFrame, params: dict,
                  extra: tuple[str, ...] = ()) -> HistGradientBoostingRegressor:
    """Points given that he played: trained on rows with minutes only."""
    return fit(df[df["actual_minutes"] > 0], params, features=FEATURES + tuple(extra))


def two_part(p_played: pd.Series, s_model: HistGradientBoostingRegressor, df: pd.DataFrame) -> pd.Series:
    """P x S, both non-negative so the product is too."""
    return p_played * predict(s_model, df)


def fit_ex_dc(df: pd.DataFrame, params: dict,
              extra: tuple[str, ...] = ()) -> HistGradientBoostingRegressor:
    """Points without DC points, from inputs without DC points (plus `extra`, for experiments)."""
    return fit(df, params, target="points_ex_dc", features=FEATURES_EX_DC + tuple(extra))


def dc_rate(df: pd.DataFrame, k: int) -> pd.Series:
    """Chance that he earns the DC points in a match he plays.

    (his hits + k x position's share) / (his appearances + k): as if he had played k extra
    matches at his position's average. One lucky match in GW1 then doesn't read as 100%, and
    with many matches his own record takes over. A formula, not a trained model, because the
    first training season has no DC data to learn from. 0 where the position can't earn them
    or nothing was measured (dc_prior is NULL).
    """
    rate = (df["dc_hits"] + k * df["dc_prior"]) / (df["dc_chances"] + k)
    return rate.astype(float).fillna(0.0)


def trees_dc(ex_dc: pd.Series, p_played: pd.Series, rate: pd.Series) -> pd.Series:
    """Trees already average over "might not play", so only the DC part needs P."""
    return ex_dc + DC_POINTS * p_played * rate


def two_part_dc(s_ex_dc: pd.Series, p_played: pd.Series, rate: pd.Series) -> pd.Series:
    """Both parts are "if he plays", so P multiplies the sum."""
    return p_played * (s_ex_dc + DC_POINTS * rate)


def choose_dc(train: pd.DataFrame, val: pd.DataFrame, p_val: pd.Series,
              extra: tuple[str, ...] = ()) -> tuple[dict, pd.DataFrame, dict]:
    """Pick GRID entry and k together, per model, by RMSE of the final sum against real points.
    Returns (choices, every combination's RMSE, the chosen validation predictions)."""
    rates = {k: dc_rate(val, k) for k in DC_KS}
    played = train[train["actual_minutes"] > 0]
    rows, preds = [], {}
    for i, params in enumerate(GRID):
        ex_dc = predict(fit_ex_dc(train, params, extra), val)
        s_ex_dc = predict(fit_ex_dc(played, params, extra), val)
        for k, rate in rates.items():
            for version, p in ((TREES_V3, trees_dc(ex_dc, p_val, rate)),
                               (TWO_PART_V3, two_part_dc(s_ex_dc, p_val, rate))):
                preds[version, i, k] = p
                rmse = float(np.sqrt(np.mean((p - val["points"]) ** 2)))
                rows.append({"model": version, "loss": params["loss"],
                             "max_iter": params["max_iter"], "k": k, "rmse": rmse, "grid": i})
    grid = pd.DataFrame(rows)
    chosen, best = {}, {}
    for version, g in grid.groupby("model"):
        r = g.loc[g["rmse"].idxmin()]
        chosen[version] = {"params": GRID[int(r["grid"])], "k": int(r["k"])}
        best[version] = preds[version, int(r["grid"]), int(r["k"])]
    return chosen, grid.drop(columns="grid"), best


def predict_dc(train: pd.DataFrame, df: pd.DataFrame, p_played: pd.Series, chosen: dict,
               extra: tuple[str, ...] = ()) -> tuple[dict[str, pd.Series], pd.Series]:
    """Fit both v3 models on `train` with the chosen settings and predict `df`.

    Returns (predictions per version, S "if he plays"). S is the two-part model's points
    without DC points + the expected DC points, so that P x S is exactly its prediction.
    """
    t, s = chosen[TREES_V3], chosen[TWO_PART_V3]
    ex_dc = predict(fit_ex_dc(train, t["params"], extra), df)
    s_ex_dc = predict(fit_ex_dc(train[train["actual_minutes"] > 0], s["params"], extra), df)
    s_rate = dc_rate(df, s["k"])
    return ({TREES_V3: trees_dc(ex_dc, p_played, dc_rate(df, t["k"])),
             TWO_PART_V3: two_part_dc(s_ex_dc, p_played, s_rate)},
            s_ex_dc + DC_POINTS * s_rate)


def name(params: dict) -> str:
    return f"trees[{params['loss']}, {params['max_iter']}]"


def two_part_name(params: dict) -> str:
    return f"two_part[{params['loss']}, {params['max_iter']}]"


def run(conn: psycopg.Connection, write: bool = True) -> Result:
    df = load(conn)
    known = df[df["points"].notna()]
    train = known[known.season.isin(SPLIT["train"])]
    val = known[known.season.isin(SPLIT["validate"])]
    test = known[known.season.isin(SPLIT["test"])]

    # 1. tune on validation
    val_preds = {**baselines(val), "fpl_xp (h=0 only)": val["baseline_fpl_xp"]}
    for params in GRID:
        val_preds[name(params)] = predict(fit(train, params), val)
    # P(plays): size chosen by validation log loss.
    val_played = (val["actual_minutes"] > 0).astype(int)
    p_models = {n: fit_played(train, n) for n in P_ITERS}
    p_val = {n: predict_played(m, val) for n, m in p_models.items()}
    p_iter = min(P_ITERS, key=lambda n: log_loss(val_played, p_val[n]))
    # S: chosen by the RMSE of the product over all rows, with the chosen P.
    tp_names = {}
    for params in GRID:
        tp_names[two_part_name(params)] = params
        val_preds[two_part_name(params)] = two_part(
            p_val[p_iter], fit_if_played(train, params), val)
    val_report = report(val, val_preds)
    all_rows = val_report[val_report.group == "all"].set_index("model")
    tree_names = [name(p) for p in GRID]
    chosen = GRID[tree_names.index(all_rows.loc[tree_names, "rmse"].idxmin())]
    tp_list = list(tp_names)
    chosen_s = tp_names[all_rows.loc[tp_list, "rmse"].idxmin()]
    # Aliases so the tables show the chosen models under their release names.
    val_preds[TREES_VERSION] = val_preds[name(chosen)]
    val_preds[TWO_PART_VERSION] = val_preds[two_part_name(chosen_s)]
    # v3 has its own P, fitted with minutes_last and sized on its own log loss; v1's P above
    # stays as it was, so nothing about v1 changes.
    p3_models = {n: fit_played(train, n, V3_EXTRA) for n in P_ITERS}
    p3_val = {n: predict_played(m, val) for n, m in p3_models.items()}
    p3_iter = min(P_ITERS, key=lambda n: log_loss(val_played, p3_val[n]))
    chosen_v3, v3_grid, v3_val = choose_dc(train, val, p3_val[p3_iter], V3_EXTRA)
    val_preds.update(v3_val)
    val_report = report(val, val_preds)
    calib = {"validation": {"log_loss": log_loss(val_played, p_val[p_iter]),
                            "table": calibration(val_played, p_val[p_iter]),
                            "detail": p_report(val, p_val[p_iter])}}
    p_v3 = {"validation": {"log_loss": log_loss(val_played, p3_val[p3_iter]), "p_iter": p3_iter}}

    # 2. test once
    # The injury rule needs no tuning, and the training seasons have no
    # snapshots anyway, so it's first scored here, on the test season.
    tv = pd.concat([train, val])
    model = fit(tv, chosen)
    trees_test = predict(model, test)
    p_test = predict_played(fit_played(tv, p_iter), test)
    s_test = fit_if_played(tv, chosen_s)
    tp_test = two_part(p_test, s_test, test)
    s_only = predict(s_test, test)
    f = availability.factor(test["chance_next"], test["horizon"], test["flag_status"],
                            test["out_until"], test["kickoff_utc"])
    p_cap = availability.cap(p_test, test["chance_next"], test["horizon"], test["flag_status"],
                             test["out_until"], test["kickoff_utc"])
    test_preds = {**baselines(test), TREES_VERSION: trees_test,
                  AVAIL_VERSION: with_flag(test, trees_test),
                  TWO_PART_VERSION: tp_test,
                  TWO_PART_AVAIL_VERSION: p_test * f * s_only,
                  TWO_PART_CAP_VERSION: p_cap * s_only}
    p3_test = predict_played(fit_played(tv, p3_iter, V3_EXTRA), test)
    v3_test, _ = predict_dc(tv, test, p3_test, chosen_v3, V3_EXTRA)
    for version, p in v3_test.items():
        test_preds[version] = p
        test_preds[f"{version}_avail"] = with_flag(test, p)
    test_report = report(test, test_preds)
    test_played = (test["actual_minutes"] > 0).astype(int)
    calib["test"] = {"log_loss": log_loss(test_played, p_test),
                     "table": calibration(test_played, p_test),
                     "detail": p_report(test, p_test)}
    p_v3["test"] = {"log_loss": log_loss(test_played, p3_test), "p_iter": p3_iter}

    # 3. refit on every known answer, predict the live deadline
    written: dict[str, int] = {}
    if write:
        season = load_config()["current_season"]
        live = df[(df.season == season) & (df.decision_gw == df[df.season == season].decision_gw.max())]
        final = fit(known, chosen)
        trees_live = predict(final, live)
        p_live = predict_played(fit_played(known, p_iter), live)
        s_model = fit_if_played(known, chosen_s)
        tp_live = two_part(p_live, s_model, live)
        # S itself, shown in the UI as "if he plays". The availability flag acts
        # on P only, so both two-part versions share the same S.
        s_live = predict(s_model, live).clip(lower=0)
        # v3: its own P (with minutes_last). Its "if he plays" is S without DC points + expected
        # DC points, the same S in both two-part versions, so that P = pred_points / S holds.
        p3_live = predict_played(fit_played(known, p3_iter, V3_EXTRA), live)
        v3_live, s3_live = predict_dc(known, live, p3_live, chosen_v3, V3_EXTRA)
        # Order matters: the UI shows the newest model_version, so SHOWN_VERSION is
        # written after every other version (write_order).
        outputs = {**baselines(live), TREES_VERSION: trees_live,
                   TWO_PART_VERSION: tp_live,
                   TWO_PART_AVAIL_VERSION: with_flag(live, tp_live),
                   TREES_V3: v3_live[TREES_V3],
                   TREES_V3_AVAIL: with_flag(live, v3_live[TREES_V3]),
                   TWO_PART_V3: v3_live[TWO_PART_V3],
                   TWO_PART_V3_AVAIL: with_flag(live, v3_live[TWO_PART_V3]),
                   AVAIL_VERSION: with_flag(live, trees_live)}
        if_plays = {TWO_PART_VERSION: s_live, TWO_PART_AVAIL_VERSION: s_live,
                    TWO_PART_V3: s3_live, TWO_PART_V3_AVAIL: s3_live}
        for version in write_order(outputs):
            p = outputs[version]
            created = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            s_col = if_plays[version].astype(float) if version in if_plays else [None] * len(live)
            rows = zip(live.season, live.opta_code, live.decision_gw, live.fpl_fixture_id,
                       live.gameweek, live.horizon, p.astype(float), s_col)
            written[version] = write_predictions(conn, version, rows, created)

    return Result(val_report, test_report, chosen, written, calib, chosen_v3, v3_grid, p_v3)
