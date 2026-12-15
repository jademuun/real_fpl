"""Train, compare on the validation season, test once, then predict live.

The sequence, and why each step uses the seasons it does:
  1. Tune on train (2024-25) -> score on validate (2025-26). Every choice
     (loss, size) is made here.
  2. Refit the chosen setup on train + validate -> score on test (2026-27,
     finished matches). Looked at once: it's the honest estimate of how the
     model does on a season it has never seen.
  3. Refit on everything with a known answer -> predict the live deadline and
     write to `predictions`, baselines first and the flag-adjusted trees last,
     so they are the newest model_version (the UI shows the newest).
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
from ..features.model_rows import FEATURES
from . import availability
from .evaluate import SPLIT, calibration, log_loss, p_report, report
from .predictions import write_predictions

TREES_VERSION = "trees_v1"
# The trees with FPL's injury flag applied on top (availability.py). Written
# last, so it's the newest model_version and the one the UI shows; trees_v1
# stays alongside for comparison.
AVAIL_VERSION = "trees_v1_avail"
# Two-part model: P(plays) x points-if-played. Rows with 0 minutes score exactly
# 0, so E[points] = P(played) x E[points | played] with no approximation.
TWO_PART_VERSION = "two_part_v1"
TWO_PART_AVAIL_VERSION = "two_part_v1_avail"  # P x chance/100 (same rule as trees)
TWO_PART_CAP_VERSION = "two_part_v1_cap"      # min(P, chance/100); test report only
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


def load(conn: psycopg.Connection) -> pd.DataFrame:
    # Sorted by the primary key: without an ORDER BY a table scan returns rows in whatever
    # order the engine likes, and row order can change the trees.
    df = read_df(conn, "SELECT * FROM model_rows "
                       "ORDER BY season, opta_code, decision_gw, fpl_fixture_id")
    # Trees treat a category as a set of labels, not a number (DEF isn't "2").
    df["position"] = df["position"].astype("category")
    # chance_next rides along for the injury rule; it's not in FEATURES, so no
    # model trains on it.
    return availability.attach(df, conn)


def with_flag(df: pd.DataFrame, p: pd.Series) -> pd.Series:
    return p * availability.factor(df["chance_next"], df["horizon"], df["flag_status"])


def baselines(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {"baseline_season": df["points_pm"], "baseline_last4": df["points_l4"]}


def fit(df: pd.DataFrame, params: dict) -> HistGradientBoostingRegressor:
    y = df["points"].astype(float)
    if params["loss"] == "poisson":
        # Poisson can't take negative targets; the rare negative match (red
        # card, own goals; min -5) counts as 0 for this loss only.
        y = y.clip(lower=0)
    # A column with no values in the training seasons can teach nothing, and
    # scikit-learn crashes on it rather than skipping it. dc_hit_rate is the
    # real case: the defensive-contribution rule began in 2025-26, so a model
    # trained on 2024-25 alone can't use it; one trained on later seasons can.
    cols = [c for c in FEATURES if df[c].notna().any()]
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


def usable(df: pd.DataFrame) -> list[str]:
    """FEATURES with at least one value (see the note in `fit`)."""
    return [c for c in FEATURES if df[c].notna().any()]


def fit_played(df: pd.DataFrame, max_iter: int) -> HistGradientBoostingClassifier:
    """P(plays): did he get any minutes? `actual_minutes` is the target side, so
    it only builds the label here and is never a feature."""
    model = HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.05, max_iter=max_iter,
        categorical_features="from_dtype", early_stopping=False, random_state=0)
    return model.fit(df[usable(df)], (df["actual_minutes"] > 0).astype(int))


def predict_played(model: HistGradientBoostingClassifier, df: pd.DataFrame) -> pd.Series:
    cols = list(model.feature_names_in_)
    return pd.Series(model.predict_proba(df[cols])[:, 1], index=df.index)


def fit_if_played(df: pd.DataFrame, params: dict) -> HistGradientBoostingRegressor:
    """Points given that he played: trained on rows with minutes only."""
    return fit(df[df["actual_minutes"] > 0], params)


def two_part(p_played: pd.Series, s_model: HistGradientBoostingRegressor, df: pd.DataFrame) -> pd.Series:
    """P x S, both non-negative so the product is too."""
    return p_played * predict(s_model, df)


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
    val_report = report(val, val_preds)
    calib = {"validation": {"log_loss": log_loss(val_played, p_val[p_iter]),
                            "table": calibration(val_played, p_val[p_iter]),
                            "detail": p_report(val, p_val[p_iter])}}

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
    f = availability.factor(test["chance_next"], test["horizon"], test["flag_status"])
    p_cap = availability.cap(p_test, test["chance_next"], test["horizon"], test["flag_status"])
    test_preds = {**baselines(test), TREES_VERSION: trees_test,
                  AVAIL_VERSION: with_flag(test, trees_test),
                  TWO_PART_VERSION: tp_test,
                  TWO_PART_AVAIL_VERSION: p_test * f * s_only,
                  TWO_PART_CAP_VERSION: p_cap * s_only}
    test_report = report(test, test_preds)
    test_played = (test["actual_minutes"] > 0).astype(int)
    calib["test"] = {"log_loss": log_loss(test_played, p_test),
                     "table": calibration(test_played, p_test),
                     "detail": p_report(test, p_test)}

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
        # Order matters: the UI shows the newest model_version, so trees_v1_avail
        # must be written after both two-part versions.
        outputs = {**baselines(live), TREES_VERSION: trees_live,
                   TWO_PART_VERSION: tp_live,
                   TWO_PART_AVAIL_VERSION: with_flag(live, tp_live),
                   AVAIL_VERSION: with_flag(live, trees_live)}
        for version, p in outputs.items():
            created = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            s_col = (s_live.astype(float) if version in (TWO_PART_VERSION, TWO_PART_AVAIL_VERSION)
                     else [None] * len(live))
            rows = zip(live.season, live.opta_code, live.decision_gw, live.fpl_fixture_id,
                       live.gameweek, live.horizon, p.astype(float), s_col)
            written[version] = write_predictions(conn, version, rows, created)

    return Result(val_report, test_report, chosen, written, calib)
