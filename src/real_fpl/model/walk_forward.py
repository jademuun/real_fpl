"""Walk-forward evaluation (task 017): score the models the way they are used.

`train` scores a model frozen at the start of a season, but the live model is refitted every
time. Here, for each deadline t of a season, the model fitted on everything known before t
predicts the rows decided at t. Three schedules say which fit serves which deadline:

  frozen   the fit at GW2 only
  every 4  the fits at GW2, 6, 10, ...
  weekly   the fit at every deadline

A fit at t is the same for every schedule, so every deadline is fitted once and the schedules
only pick which fit's predictions to use.

Everything here is a pure function on data frames (no database, no network), so tests can run
on a few hand-made rows. The one thing that must not go wrong is the filter in `training_rows`:
it uses `gameweek` (when the match is played), never `decision_gw`. A row decided at GW t-1
can be about a match in GW t+1, whose result a fit at t must not see.
"""

from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..features.model_rows import DC_INPUTS, FEATURES, FEATURES_EX_DC, FEATURES_LAST
from . import train
from .evaluate import SPLIT, bootstrap_mse_diff, metrics

FIRST_DEADLINE = 2
# Earlier seasons a fit may use, per season scored. Never 2022-23 / 2023-24 (015: fake zeros).
EARLIER = {"2025-26": ("2024-25",), "2026-27": ("2024-25", "2025-26")}
NEVER = ("2022-23", "2023-24")
# GW16 on of 2026-27 stays unseen: 016a needs it for its own test (fixed here, not an option).
CAP_SEASON, CAP_GW = "2026-27", 15
SCHEDULES = ("frozen", "every 4", "weekly")
MODELS = ("trees_v1", "trees_v3", "trees_v3_without")
KEYS = ["season", "opta_code", "decision_gw", "fpl_fixture_id"]
# What a verdict may call "no real difference" (about half of minutes_last's -0.06).
EQUIV = 0.03
# Phases of a season, by deadline, for the curve (2026-27 is cut at GW15).
PHASES = {"2025-26": ((2, 13), (14, 26), (27, 38)), "2026-27": ((2, 8), (9, 15))}


# ---------------------------------------------------------------- which rows, which fit

def restrict(df: pd.DataFrame) -> pd.DataFrame:
    """Known rows of the seasons in SPLIT; 2026-27 only through GW15 (decision_gw and gameweek)."""
    seasons = [s for group in SPLIT.values() for s in group]
    out = df[df["season"].isin(seasons) & df["points"].notna()]
    over = (out["season"] == CAP_SEASON) & ((out["decision_gw"] > CAP_GW) | (out["gameweek"] > CAP_GW))
    return out[~over]


def deadlines(df: pd.DataFrame, season: str) -> list[int]:
    d = df.loc[df["season"] == season, "decision_gw"]
    return sorted(int(t) for t in d.unique() if t >= FIRST_DEADLINE)


def training_rows(df: pd.DataFrame, season: str, t: int) -> pd.DataFrame:
    """The rows a fit at deadline t may learn from: the earlier seasons, and this season's
    rows whose match was played BEFORE gameweek t (`gameweek < t`, not `decision_gw < t`)."""
    earlier = df["season"].isin(EARLIER[season])
    own = (df["season"] == season) & (df["gameweek"] < t)
    return df[earlier | own]


def prediction_rows(df: pd.DataFrame, season: str, s: int) -> pd.DataFrame:
    """Rows the fit at s predicts: every deadline from s on (the schedules pick from these)."""
    return df[(df["season"] == season) & (df["decision_gw"] >= s)]


def fit_for(t: int, schedule: str, first: int = FIRST_DEADLINE) -> int:
    """Which fit serves deadline t."""
    if schedule == "frozen":
        return first
    if schedule == "every 4":
        return first + 4 * ((t - first) // 4)
    if schedule == "weekly":
        return t
    raise ValueError(schedule)


def check_fit_rows(train_df: pd.DataFrame, df: pd.DataFrame, season: str, t: int) -> None:
    """The script's guard for every fit: no later season, none of 2022-23/2023-24, none of 2026-27
    above GW15, and every training row kicked off before the first match of GW t."""
    seasons = set(train_df["season"].unique())
    assert seasons <= set(EARLIER[season]) | {season}, f"later season in the fit at {season} GW{t}"
    assert not seasons & set(NEVER), "2022-23 or 2023-24 in a fit"
    cap = train_df[train_df["season"] == CAP_SEASON]
    assert (cap[["decision_gw", "gameweek"]].max(axis=None) <= CAP_GW) if len(cap) else True, \
        "2026-27 above GW15 in a fit"
    first = pd.to_datetime(df.loc[(df["season"] == season) & (df["gameweek"] == t), "kickoff_utc"],
                           utc=True).min()
    assert pd.to_datetime(train_df["kickoff_utc"], utc=True).max() < first, \
        f"a training row kicked off at or after the first match of GW{t} ({season})"


# ---------------------------------------------------------------- the fit

def settings_from(chosen: dict, chosen_v3: dict, p_iter: int) -> dict:
    """The settings `train` chose, for every schedule: v1's trees, v3's trees and DC `k`, and v3's P size."""
    t3 = chosen_v3[train.TREES_V3]
    return {"v1_params": dict(chosen), "v3_params": dict(t3["params"]), "v3_k": int(t3["k"]),
            "p_iter": int(p_iter)}


def fit_predict(train_df: pd.DataFrame, rows: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Fit the three models on `train_df`, predict `rows`. Built from train.py's own functions."""
    out = rows[KEYS + ["gameweek", "horizon"]].copy()
    out["trees_v1"] = train.predict(train.fit(train_df, settings["v1_params"]), rows)
    rate = train.dc_rate(rows, settings["v3_k"])
    for col, extra in (("trees_v3", FEATURES_LAST), ("trees_v3_without", ())):
        p = train.predict_played(train.fit_played(train_df, settings["p_iter"], extra), rows)
        ex_dc = train.predict(train.fit_ex_dc(train_df, settings["v3_params"], extra), rows)
        out[col] = train.trees_dc(ex_dc, p, rate)
    return out


HASH_COLS = list(dict.fromkeys(KEYS + ["gameweek", "horizon", "kickoff_utc", "points", "points_ex_dc",
                                       "actual_minutes", *FEATURES, *FEATURES_EX_DC, *FEATURES_LAST,
                                       *DC_INPUTS]))


def _frame_hash(h, df: pd.DataFrame) -> None:
    cols = [c for c in HASH_COLS if c in df.columns]
    h.update(",".join(cols).encode())
    h.update(pd.util.hash_pandas_object(df[cols].reset_index(drop=True), index=False).values.tobytes())


def fit_hash(settings: dict, train_df: pd.DataFrame, rows: pd.DataFrame) -> str:
    """Changes if the settings, the feature columns, the rows (keys and values) or the code change."""
    h = hashlib.sha256()
    h.update(repr(sorted(settings.items())).encode())
    h.update(repr((FEATURES, FEATURES_EX_DC, FEATURES_LAST)).encode())
    _frame_hash(h, train_df)
    _frame_hash(h, rows)
    for f in (Path(__file__), Path(train.__file__)):
        h.update(f.read_bytes())
    return h.hexdigest()


def cache_path(out_dir: Path, season: str, s: int) -> Path:
    return Path(out_dir) / f"{season}_fit_gw{s:02d}.pkl"


def load_cached(path: Path, digest: str) -> pd.DataFrame | None:
    if not path.exists():
        return None
    saved = pickle.loads(path.read_bytes())
    return saved["preds"] if saved["hash"] == digest else None


def save_cached(path: Path, digest: str, settings: dict, preds: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"hash": digest, "settings": settings, "preds": preds}))


def run_fit(task: tuple) -> tuple[int, pd.DataFrame, float]:
    """Worker: one fit, with the threads limited so processes x threads stays within the cores."""
    from threadpoolctl import threadpool_limits
    key, train_df, rows, settings, threads = task
    t0 = time.perf_counter()
    with threadpool_limits(limits=threads):
        preds = fit_predict(train_df, rows, settings)
    return key, preds, time.perf_counter() - t0


# ---------------------------------------------------------------- picking and scoring

def assemble(preds_by_fit: dict[int, pd.DataFrame], schedule: str) -> pd.DataFrame:
    """For each deadline, the predictions of the fit this schedule uses, with the same row order
    for every schedule (sorted by key) so that schedules can be compared row by row."""
    parts = []
    for s, p in preds_by_fit.items():
        serves = {t: fit_for(int(t), schedule) for t in p["decision_gw"].unique()}
        parts.append(p[p["decision_gw"].map(serves) == s])
    out = pd.concat(parts)
    return out.sort_values(KEYS).reset_index(drop=True)


def attach_truth(preds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Add points, position and minutes_l4 (what the score groups need) from the rows."""
    extra = df[KEYS + ["points", "position", "minutes_l4"]]
    out = preds.merge(extra, on=KEYS, how="left", validate="one_to_one")
    assert out["points"].notna().all()
    return out


def group_masks(d: pd.DataFrame) -> dict[str, pd.Series]:
    g = {"all": pd.Series(True, index=d.index)}
    for pos in ("GKP", "DEF", "MID", "FWD"):
        g[pos] = d["position"] == pos
    g["regulars (minutes_l4>=60)"] = d["minutes_l4"] >= 60
    for h in (0, 1, 2):
        g[f"h={h}"] = d["horizon"] == h
    return g


def score_table(frames: dict[str, pd.DataFrame], season: str) -> pd.DataFrame:
    """n, RMSE, MSE, Poisson deviance and bias of every model, schedule and group."""
    rows = []
    for sched, d in frames.items():
        for gname, m in group_masks(d).items():
            for model in MODELS:
                r = metrics(d.loc[m, "points"], d.loc[m, model])
                rows.append({"season": season, "model": model, "schedule": sched, "group": gname,
                             "n": r["n"], "rmse": r["rmse"], "mse": r["rmse"] ** 2,
                             "poisson_dev": r["poisson_dev"], "bias": r["bias"]})
    return pd.DataFrame(rows)


def mse(d: pd.DataFrame, model: str) -> float:
    return float(np.mean((d[model] - d["points"]) ** 2))


def diff_intervals(d_new: pd.DataFrame, d_base: pd.DataFrame, col_new: str, col_base: str) -> dict:
    """MSE(new) - MSE(base) with two 95% intervals: resampling players and resampling matches
    (season + gameweek joined into one label). `d_new` and `d_base` have the same rows."""
    assert (d_new[KEYS].to_numpy() == d_base[KEYS].to_numpy()).all()
    y = d_new["points"].to_numpy()
    by_player = bootstrap_mse_diff(d_new["opta_code"].to_numpy(), y, d_new[col_new], d_base[col_base])
    label = (d_new["season"] + "-" + d_new["gameweek"].astype(str)).to_numpy()
    by_gameweek = bootstrap_mse_diff(label, y, d_new[col_new], d_base[col_base])
    return {"diff": by_player[0], "player": (by_player[1], by_player[2]),
            "by_gw": (by_gameweek[1], by_gameweek[2])}


def verdict_q1(iv: dict) -> str:
    """The rule fixed in the spec, first line that fits. BOTH intervals must meet the condition."""
    both = (iv["player"], iv["by_gw"])
    if all(lo >= -EQUIV and hi <= EQUIV for lo, hi in both):
        return "no real difference"
    if all(hi < 0 for lo, hi in both):
        return "refitting helps"
    if all(lo > 0 for lo, hi in both):
        return "refitting hurts"
    return "can't tell"


def verdict_q2(iv: dict) -> str:
    both = (iv["player"], iv["by_gw"])
    if all(hi < 0 for lo, hi in both):
        return "better"
    if all(lo > 0 for lo, hi in both):
        return "worse"
    return "unclear"


def question1(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for new, base in (("weekly", "frozen"), ("every 4", "frozen"), ("weekly", "every 4")):
            iv = diff_intervals(frames[new], frames[base], model, model)
            rows.append({"model": model, "comparison": f"{new} - {base}", "diff": iv["diff"],
                         "by player": iv["player"], "by gameweek": iv["by_gw"], "verdict": verdict_q1(iv)})
    return pd.DataFrame(rows)


def curve(frames: dict[str, pd.DataFrame], model: str) -> pd.DataFrame:
    """Per deadline: n, MSE frozen, MSE weekly and the difference."""
    rows = []
    for t, f in frames["frozen"].groupby("decision_gw"):
        w = frames["weekly"][frames["weekly"]["decision_gw"] == t]
        rows.append({"deadline": int(t), "n": len(f), "frozen": mse(f, model), "weekly": mse(w, model),
                     "diff": mse(w, model) - mse(f, model)})
    return pd.DataFrame(rows)


def phase_table(frames: dict[str, pd.DataFrame], season: str, model: str, stat: str = "mse") -> pd.DataFrame:
    """Weekly minus frozen over the phases of the season (by deadline). stat: "mse" or "bias"."""
    def value(d):
        return mse(d, model) if stat == "mse" else float(d[model].mean() - d["points"].mean())
    rows = []
    for lo, hi in PHASES[season]:
        sel = {s: f[(f["decision_gw"] >= lo) & (f["decision_gw"] <= hi)] for s, f in frames.items()
               if s in ("frozen", "weekly")}
        rows.append({"deadlines": f"GW{lo}-{hi}", "n": len(sel["frozen"]), "frozen": value(sel["frozen"]),
                     "weekly": value(sel["weekly"]), "weekly - frozen": value(sel["weekly"]) - value(sel["frozen"])})
    return pd.DataFrame(rows)


def question2(frames: dict[str, pd.DataFrame]) -> dict:
    """trees_v3 minus trees_v3_without under frozen and under weekly."""
    out = {}
    for sched in ("frozen", "weekly"):
        d = frames[sched]
        iv = diff_intervals(d, d, "trees_v3", "trees_v3_without")
        iv["verdict"] = verdict_q2(iv)
        out[sched] = iv
    out["change"] = out["weekly"]["diff"] - out["frozen"]["diff"]
    out["agree"] = out["weekly"]["verdict"] == out["frozen"]["verdict"]
    return out
