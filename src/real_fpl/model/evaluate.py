"""Scoring predictions against what happened.

Primary measure: RMSE (square root of the mean squared error). Squared error is
the one that rewards predicting the *mean*, which is what per-match expected
points must be so they can be summed (LEARNING §22). MAE is shown because it is
easy to read ("off by about 1 point"), but never used to pick a winner.

Also reported:
  poisson_dev  Poisson deviance: the natural error measure for non-negative
               counts with many zeros. Lower is better.
  corr         does the prediction order players right? (ignores level)
  bias         mean prediction minus mean actual: is the level right?

Every score is given overall and per group, because 36% of rows are players
who haven't played this season: predicting ~0 for them is trivially right and
makes all models look alike. The groups are where models actually differ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Season-based split, never random: neighbouring rows share target matches
# (LEARNING §18), so a random split would leak answers into training.
SPLIT = {"train": ("2024-25",), "validate": ("2025-26",), "test": ("2026-27",)}


def poisson_deviance(y: np.ndarray, p: np.ndarray) -> float:
    """Mean Poisson deviance. Targets are clipped at 0 (the rare negative match
    score) and predictions floored just above 0, where the formula is defined."""
    y = np.clip(y, 0, None)
    p = np.clip(p, 1e-6, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        ylogy = np.where(y > 0, y * np.log(y / p), 0.0)
    return float(np.mean(2 * (ylogy - (y - p))))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Mean log loss of probabilities p for 0/1 outcomes y (lower is better)."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration(y: np.ndarray, p: np.ndarray, buckets: int = 10) -> pd.DataFrame:
    """Per bucket of predicted probability (equal-count): mean predicted vs the
    actual share. Matters because P is multiplied into the final prediction."""
    d = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    d["bucket"] = pd.qcut(d["p"].rank(method="first"), buckets, labels=False) + 1
    return (d.groupby("bucket").agg(n=("y", "size"), mean_pred=("p", "mean"),
                                    actual=("y", "mean")).reset_index())


# Fine bins of raw P, chosen to zoom in on the top: with 10 equal-count buckets the
# regulars all land in the last one and a gap like "0.84 predicted vs 0.91 actual" averages away.
FINE_EDGES = (0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0)


def calibration_bins(y: np.ndarray, p: np.ndarray, edges=FINE_EDGES) -> pd.DataFrame:
    """Calibration in bins of *fixed* P ranges [lo, hi); the last bin also holds P == 1.

    Every bin is returned, even an empty one (n = 0, means NaN), so tables from different
    groups or seasons line up row for row. Note n counts rows, not independent events: one
    player's match appears up to 3 times (horizons 0/1/2) and a player's rows are correlated,
    so the effective sample is smaller than n and small gaps in small bins mean nothing.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = list(edges)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == len(edges) - 2
        m = (p >= lo) & ((p <= hi) if last else (p < hi))
        n = int(m.sum())
        rows.append({"bin": f"{lo:.2f}-{hi:.2f}", "n": n,
                     "mean_pred": float(p[m].mean()) if n else float("nan"),
                     "actual": float(y[m].mean()) if n else float("nan")})
    return pd.DataFrame(rows)


def regular(df: pd.DataFrame, strict: bool = False) -> pd.Series:
    """Who is a "regular", from features only (the past, never the outcome).

    minutes_l4 is the average over his last 4 listed matches, start_rate the share of this
    season's listed matches he started. strict=True is the near-certain starter, to ask
    whether P can tell *those* apart from ordinary regulars.
    """
    if strict:
        return (df["start_rate"] >= 0.95) & (df["minutes_l4"] >= 85)
    return (df["minutes_l4"] >= 75) & (df["start_rate"] >= 0.8)


def by_horizon(df: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """n, mean P and actual share per horizon (0 = next match)."""
    d = pd.DataFrame({"h": df["horizon"].to_numpy(), "y": np.asarray(y, float),
                      "p": np.asarray(p, float)})
    return (d.groupby("h").agg(n=("y", "size"), mean_pred=("p", "mean"), actual=("y", "mean"))
            .reset_index().rename(columns={"h": "horizon"}))


def p_report(df: pd.DataFrame, p: pd.Series) -> dict[str, pd.DataFrame]:
    """The P(plays) tables printed by `train` on every run (task 003a).

    Bias (is mean P right?) and separation (does P rank near-certain starters above the
    rest?) are different questions; the groups let you see both. Rows whose outcome is not
    known yet are dropped. Reads only; nothing here changes a prediction.
    """
    known = df["actual_minutes"].notna()
    d, p = df[known], p[known]
    y = (d["actual_minutes"] > 0).astype(float)
    reg, strict = regular(d), regular(d, strict=True)
    return {
        "all rows": calibration_bins(y, p),
        "regulars": calibration_bins(y[reg], p[reg]),
        "strict regulars": calibration_bins(y[strict], p[strict]),
        "by horizon, all": by_horizon(d, y, p),
        "by horizon, regulars": by_horizon(d[reg], y[reg], p[reg]),
    }


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return {
        "n": len(y),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "poisson_dev": poisson_deviance(y, p),
        "mae": float(np.mean(np.abs(p - y))),
        "corr": float(np.corrcoef(p, y)[0, 1]) if len(y) > 1 and np.std(p) > 0 else float("nan"),
        "bias": float(np.mean(p) - np.mean(y)),
    }


def groups(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Row masks for the report. All defined from features (the past), never
    from the outcome -- grouping by "did he play?" would itself be a leak."""
    out = {
        "all": pd.Series(True, index=df.index),
        "regulars (60+ min, last 4)": df["minutes_l4"] >= 60,
        "next match only (h=0)": df["horizon"] == 0,
        "GKP": df["position"] == "GKP",
        "DEF": df["position"] == "DEF",
        "MID": df["position"] == "MID",
        "FWD": df["position"] == "FWD",
    }
    # FPL's injury flag, as of the snapshot before the deadline (availability.py),
    # so it's known in advance like the groups above. The injury rule only
    # changes these rows, so this is where it wins or loses.
    if "chance_next" in df:
        out["flagged by FPL (chance < 100)"] = df["chance_next"] < 100
    return out


def report(df: pd.DataFrame, preds: dict[str, pd.Series]) -> pd.DataFrame:
    """One row per (group, model): the scores of each prediction column."""
    out = []
    for gname, mask in groups(df).items():
        for model, p in preds.items():
            m = mask & p.notna() & df["points"].notna()
            if m.sum() == 0:
                continue
            out.append({"group": gname, "model": model,
                        **metrics(df.loc[m, "points"], p[m])})
    return pd.DataFrame(out)


def bootstrap_mse_diff(clusters, y, p_new, p_base, draws: int = 1000, seed: int = 0,
                       level: float = 0.95) -> tuple[float, float, float]:
    """MSE(new) - MSE(base) with a bootstrap interval that resamples CLUSTERS, not rows.

    `clusters` is one label per row: the player (the usual choice), or the match (task 005, for
    columns that are the same for every player of a club in a match). A cluster is anything whose
    rows are correlated and must be drawn together. One label per row, so a key of several parts
    (season, fixture) must be joined into one value first.

    One player's rows are correlated (the same matches appear at horizons 0/1/2, and a
    player's form persists), so resampling rows would treat them as independent and make
    the interval far too narrow. Each draw picks players with replacement and takes all
    their rows. Both models are scored on the same resampled rows (paired), so luck that
    hits both cancels. A negative difference means `new` is better.

    Returns (difference on the full data, lower, upper). Comparing a model with itself
    gives exactly (0, 0, 0). The seed is fixed so the same inputs give the same interval.
    """
    y = np.asarray(y, dtype=float)
    d = (np.asarray(p_new, dtype=float) - y) ** 2 - (np.asarray(p_base, dtype=float) - y) ** 2
    codes, _ = pd.factorize(np.asarray(clusters))
    n_players = codes.max() + 1
    # Per player: the summed difference and the row count; a draw is then just sums over
    # the chosen players, with no need to rebuild the row table.
    d_sum = np.bincount(codes, weights=d, minlength=n_players)
    n_rows = np.bincount(codes, minlength=n_players).astype(float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_players, size=(draws, n_players))
    diffs = d_sum[picks].sum(axis=1) / n_rows[picks].sum(axis=1)
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.mean()), float(lo), float(hi)
