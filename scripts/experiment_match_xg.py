"""Task 005b: does v3 predict better when told the expected xG of this match, from plain averages?

    uv run python scripts/experiment_match_xg.py --run 1   # 2025-26, fitted on 2024-25: checks the script
    uv run python scripts/experiment_match_xg.py --run 2   # 2026-27 (through GW15), the test, ONCE

Read-only (`db.connect(readonly=True)`): nothing is written to the database. The rule, the settings
and the seeds are fixed in tasks/005b-match-xg-plain.md and in the constants below; nothing here is
tuned, and nothing is changed after a result is seen. Run 1 never loads 2026-27.

Every variant is `trees_v3` built from train.py's own functions, with the variant's columns added to
every fitted part (the trees and P) on top of V3_EXTRA. One set of settings for all.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from real_fpl import db
from real_fpl.model import train, walk_forward as wf
from real_fpl.model.evaluate import bootstrap_mse_diff, metrics

# ------------------------------------------------------------------ fixed before any result
PARAMS = {"loss": "poisson", "max_iter": 200, "learning_rate": 0.05}   # what `train` chose for v3 on 2025-26
K = 5
P_ITER = 200
SEEDS = tuple(range(100))
GAMMA_SHAPE, GAMMA_MEAN = 8.0, 1.4          # 005's recipe: looks like xG, knows nothing
PLAIN = ("match_xg_for_plain", "match_xg_against_plain")
RANDOM = ("rand_for", "rand_against")
# Run 1's checks (4 decimals) and run 2's base check.
RUN1_BASE, RUN1_C = 3.8479, 3.8259
RUN2_N, RUN2_MSE, RUN2_TOL = 25_766, 4.5695, 0.001
NEEDED = 95                                  # of 100 random variants
SEASONS = {1: "2025-26", 2: "2026-27"}
EARLY_GW = 12                                # report split: decision_gw up to 12 and after
PLAIN_INPUTS = ("team_xg_for_pm", "team_xg_against_pm", "opp_xg_for_pm", "opp_xg_against_pm")


# ------------------------------------------------------------------ the columns (pure)

def plain_columns(df: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Add C's two columns. `ratings` has season, t, team, mu, home; joined on (season, team,
    t = decision_gw), so a deadline only ever sees its own t. With H = home if was_home else 1/home:
        for     = team_xg_for_pm x opp_xg_against_pm / mu x H
        against = opp_xg_for_pm  x team_xg_against_pm / mu / H
    That is 005's formula with the mu's cancelled."""
    r = ratings[["season", "t", "team", "mu", "home"]].rename(columns={"t": "decision_gw"})
    m = df.merge(r, on=["season", "team", "decision_gw"], how="left", validate="many_to_one")
    m.index = df.index
    h = np.where(m["was_home"] == 1, m["home"], 1.0 / m["home"])
    out = df.copy()
    out[PLAIN[0]] = m["team_xg_for_pm"] * m["opp_xg_against_pm"] / m["mu"] * h
    out[PLAIN[1]] = m["opp_xg_for_pm"] * m["team_xg_against_pm"] / m["mu"] / h
    return out


def assert_plain_complete(df: pd.DataFrame) -> None:
    """No row lacks a rating or an average (so C never silently carries NaN)."""
    for c in PLAIN_INPUTS + PLAIN:
        assert df[c].notna().all(), f"{c} is missing on {int(df[c].isna().sum())} rows"


def club_match_draw(seed: int, season: str, fixture: int, team: int) -> float:
    """One gamma draw for a club in a match: a function of the key alone, so row order, and which
    other rows are loaded, can't change it. Shape 8, mean 1.4."""
    rng = np.random.default_rng([seed, int(season[:4]), int(fixture), int(team)])
    return float(rng.gamma(GAMMA_SHAPE, GAMMA_MEAN / GAMMA_SHAPE))


def random_columns(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Two columns of noise shaped like C's. A row's "for" is its own club's draw, its "against"
    the opponent's: every player of a club in a match gets the same pair, the two clubs mirror."""
    cache: dict = {}

    def draw(season, fixture, team):
        key = (season, fixture, team)
        if key not in cache:
            cache[key] = club_match_draw(seed, season, fixture, team)
        return cache[key]

    out = df.copy()
    out[RANDOM[0]] = [draw(s, f, t) for s, f, t in zip(df["season"], df["fpl_fixture_id"], df["team"])]
    out[RANDOM[1]] = [draw(s, f, o) for s, f, o in zip(df["season"], df["fpl_fixture_id"], df["opponent"])]
    return out


# ------------------------------------------------------------------ guards

def check_rows(train_df: pd.DataFrame, rows: pd.DataFrame, season: str) -> None:
    """No fit uses a row of the scored season (frozen fits), of 2022-23 or 2023-24; no 2026-27 row
    above GW15 is fitted or scored; only the scored season is scored."""
    seasons = set(train_df["season"].unique())
    assert seasons == set(wf.EARLIER[season]), f"fit seasons {seasons} for {season}"
    assert season not in seasons and not seasons & set(wf.NEVER)
    assert set(rows["season"].unique()) == {season}, "scored rows of another season"
    for d in (train_df, rows):
        cap = d[d["season"] == wf.CAP_SEASON]
        if len(cap):
            assert cap[["decision_gw", "gameweek"]].max(axis=None) <= wf.CAP_GW, "2026-27 above GW15"


class BaseCheckFailed(AssertionError):
    pass


def check_base_run1(mse: float) -> None:
    if round(mse, 4) != RUN1_BASE:
        raise BaseCheckFailed(f"run 1 base MSE {mse:.4f}, expected {RUN1_BASE}")


def check_base_run2(n: int, mse: float) -> None:
    if n != RUN2_N or abs(mse - RUN2_MSE) > RUN2_TOL:
        raise BaseCheckFailed(f"run 2 base: n={n}, MSE {mse:.4f}; expected n={RUN2_N}, "
                              f"MSE within {RUN2_TOL} of {RUN2_MSE}")


def fit_base_first(fit, check, names):
    """Fit "base", run its check, and only then fit the rest. If the check raises, nothing else
    is fitted. `fit(name)` returns predictions."""
    out = {"base": fit("base")}
    check(out["base"])
    for n in names:
        out[n] = fit(n)
    return out


# ------------------------------------------------------------------ the rule (pure)

def verdict(player: tuple[float, float], match: tuple[float, float],
            c_beats: int, c_loses_to: int) -> str:
    """C minus base's two 95% intervals (by player, by match) and where C's MSE falls among the 100
    random variants: c_beats = how many have a higher MSE than C, c_loses_to = how many a lower one.
    pass: both intervals wholly below 0 and C beats at least 95. drop: both wholly above 0 and C
    is worse than at least 95. Anything else: can't tell."""
    if player[1] < 0 and match[1] < 0 and c_beats >= NEEDED:
        return "pass"
    if player[0] > 0 and match[0] > 0 and c_loses_to >= NEEDED:
        return "drop"
    return "can't tell"


# ------------------------------------------------------------------ fitting

def predict_variant(train_df: pd.DataFrame, rows: pd.DataFrame, extra: tuple[str, ...],
                    two_part: bool = False) -> pd.Series:
    """trees_v3 (or two_part_v3) with `extra` columns added to every fitted part."""
    cols = train.V3_EXTRA + tuple(extra)
    p = train.predict_played(train.fit_played(train_df, P_ITER, cols), rows)
    rate = train.dc_rate(rows, K)
    if two_part:
        s = train.predict(train.fit_ex_dc(train_df[train_df["actual_minutes"] > 0], PARAMS, cols), rows)
        return train.two_part_dc(s, p, rate)
    ex_dc = train.predict(train.fit_ex_dc(train_df, PARAMS, cols), rows)
    return train.trees_dc(ex_dc, p, rate)


_DF: pd.DataFrame | None = None


def _init(df):
    global _DF
    _DF = df


def work(task):
    """Worker: one fit. task = (key, season, deadline or None, kind, seed or None, threads)."""
    from threadpoolctl import threadpool_limits
    key, season, t, kind, seed, threads = task
    df = _DF
    if t is None:
        tr = df[df["season"].isin(wf.EARLIER[season])]
        rows = df[df["season"] == season]
        check_rows(tr, rows, season)
    else:
        tr = wf.training_rows(df, season, t)
        wf.check_fit_rows(tr, df, season, t)
        rows = df[(df["season"] == season) & (df["decision_gw"] == t)]
    extra = {"base": (), "C": PLAIN, "tp_base": (), "tp_C": PLAIN}.get(kind, RANDOM)
    if kind == "rand":
        tr, rows = random_columns(tr, seed), random_columns(rows, seed)
    t0 = time.perf_counter()
    with threadpool_limits(limits=threads):
        pred = predict_variant(tr, rows, extra, two_part=kind.startswith("tp_"))
    return key, pred, time.perf_counter() - t0


# ------------------------------------------------------------------ report

def mse_of(d: pd.DataFrame, p: pd.Series) -> float:
    return float(np.mean((p.loc[d.index] - d["points"]) ** 2))


def masks(d: pd.DataFrame) -> dict[str, pd.Series]:
    g = {"all": pd.Series(True, index=d.index)}
    for pos in ("GKP", "DEF", "MID", "FWD"):
        g[pos] = d["position"] == pos
    g["regulars (minutes_l4>=60)"] = d["minutes_l4"] >= 60
    for h in (0, 1, 2):
        g[f"h={h}"] = d["horizon"] == h
    g[f"decision_gw<={EARLY_GW}"] = d["decision_gw"] <= EARLY_GW
    g[f"decision_gw>{EARLY_GW}"] = d["decision_gw"] > EARLY_GW
    return g


def score_table(d: pd.DataFrame, preds: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for g, m in masks(d).items():
        for name, p in preds.items():
            r = metrics(d.loc[m, "points"], p[m])
            rows.append({"group": g, "model": name, "n": r["n"], "mse": r["rmse"] ** 2,
                         "rmse": r["rmse"], "poisson_dev": r["poisson_dev"], "bias": r["bias"]})
    return pd.DataFrame(rows)


def intervals(d: pd.DataFrame, p_new: pd.Series, p_base: pd.Series) -> dict:
    """new - base MSE with both 95% intervals: by player, and by match (season + fixture joined)."""
    y = d["points"].to_numpy()
    by_player = bootstrap_mse_diff(d["opta_code"].to_numpy(), y, p_new.loc[d.index], p_base.loc[d.index])
    label = (d["season"] + "-" + d["fpl_fixture_id"].astype(str)).to_numpy()
    by_match = bootstrap_mse_diff(label, y, p_new.loc[d.index], p_base.loc[d.index])
    return {"diff": by_player[0], "player": by_player[1:], "match": by_match[1:], "n": len(d)}


def fmt_iv(iv: dict) -> str:
    return (f"{iv['diff']:+.4f}  by player [{iv['player'][0]:+.4f}, {iv['player'][1]:+.4f}]  "
            f"by match [{iv['match'][0]:+.4f}, {iv['match'][1]:+.4f}]  (n={iv['n']})")


def random_summary(c_mse: float, base_mse: float, rand_mse: np.ndarray) -> dict:
    d = rand_mse - base_mse
    q = np.percentile(d, [0, 5, 50, 95, 100])
    return {"lowest": q[0], "p5": q[1], "p50": q[2], "p95": q[3], "highest": q[4],
            "c_beats": int((rand_mse > c_mse).sum()), "c_loses_to": int((rand_mse < c_mse).sum()),
            "n": len(rand_mse)}


def print_summary(title, d, base, c, rand_preds):
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")
    preds = {"base": base, "C": c}
    t = score_table(d, preds)
    print(t.to_string(index=False, float_format="%.4f"))
    print("\nC - base (MSE)")
    for name, m in masks(d).items():
        if name in ("all", f"decision_gw<={EARLY_GW}", f"decision_gw>{EARLY_GW}"):
            print(f"  {name:18s} {fmt_iv(intervals(d[m], c, base))}")
    base_mse, c_mse = mse_of(d, base), mse_of(d, c)
    rand_mse = np.array([mse_of(d, p) for p in rand_preds])
    s = random_summary(c_mse, base_mse, rand_mse)
    print(f"\n{s['n']} random variants minus base (MSE): lowest {s['lowest']:+.4f}, 5th {s['p5']:+.4f}, "
          f"median {s['p50']:+.4f}, 95th {s['p95']:+.4f}, highest {s['highest']:+.4f}; "
          f"C - base = {c_mse - base_mse:+.4f}; C beats {s['c_beats']} (loses to {s['c_loses_to']})")
    return s


# ------------------------------------------------------------------ main

def load_frame(conn, seasons):
    df = wf.restrict(train.load(conn, seasons)).reset_index(drop=True)
    ratings = db.read_df(conn, "SELECT season, t, team, mu, home FROM team_ratings WHERE season = ANY(%s)",
                         (list(seasons),))
    df = plain_columns(df, ratings)
    assert_plain_complete(df)
    assert not set(df["season"]) & set(wf.NEVER)
    return df


def run_pool(df, tasks, procs):
    out = {}
    with ProcessPoolExecutor(max_workers=min(procs, len(tasks)), initializer=_init, initargs=(df,)) as pool:
        for key, pred, secs in pool.map(work, tasks):
            out[key] = pred
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, choices=(1, 2), required=True)
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    season = SEASONS[a.run]
    t0 = time.perf_counter()
    seasons = wf.EARLIER[season] + (season,)
    conn = db.connect(readonly=True)
    df = load_frame(conn, seasons)
    conn.close()
    print(f"run {a.run}: scoring {season}, fitted on {wf.EARLIER[season]}; "
          f"{ {s: len(g) for s, g in df.groupby('season')} } rows after the GW15 limit")
    d = df[df["season"] == season]
    _init(df)
    big = 8                                       # base and C run alone, with most of the cores

    def fit(kind):
        return work((kind, season, None, kind, None, big))[1]

    def check(p):
        mse = mse_of(d, p)
        print(f"base: n={len(d)}, MSE {mse:.4f}")
        (check_base_run1(mse) if a.run == 1 else check_base_run2(len(d), mse))

    try:
        main_preds = fit_base_first(fit, check, ["C"])
    except BaseCheckFailed as e:
        print(f"STOP: {e}")
        return 1
    base, c = main_preds["base"], main_preds["C"]
    print(f"C: MSE {mse_of(d, c):.4f}")
    if a.run == 1 and round(mse_of(d, c), 4) != RUN1_C:
        print(f"STOP: run 1 C MSE {mse_of(d, c):.4f}, expected {RUN1_C}")
        return 1

    tasks = [(("rand", s), season, None, "rand", s, a.threads) for s in SEEDS]
    if a.run == 2:
        tasks += [((k, t), season, t, k, None, a.threads)
                  for t in wf.deadlines(df, season) for k in ("base", "C")]
        tasks += [((k, None), season, None, k, None, a.threads) for k in ("tp_base", "tp_C")]
    res = run_pool(df, tasks, a.procs)
    rand_preds = [res["rand", s] for s in SEEDS]
    s = print_summary(f"{season}: trees_v3, base vs C vs {len(SEEDS)} random variants", d, base, c, rand_preds)
    iv = intervals(d, c, base)
    print(f"\nRULE (judged on 2026-27 only): "
          f"{verdict(iv['player'], iv['match'], s['c_beats'], s['c_loses_to']) if a.run == 2 else 'not judged'}")

    if a.run == 2:
        wfd = df[(df["season"] == season) & (df["decision_gw"] >= wf.FIRST_DEADLINE)]
        wb = pd.concat([res["base", t] for t in wf.deadlines(df, season)])
        wc = pd.concat([res["C", t] for t in wf.deadlines(df, season)])
        print(f"\n-- walk-forward (not judged): refit at every deadline GW2-15, rows decision_gw >= 2")
        print(f"  base MSE {mse_of(wfd, wb):.4f}, C MSE {mse_of(wfd, wc):.4f}")
        print(f"  C - base {fmt_iv(intervals(wfd, wc, wb))}")
        e = wfd["decision_gw"] <= EARLY_GW
        for nm, m in ((f"decision_gw<={EARLY_GW}", e), (f"decision_gw>{EARLY_GW}", ~e)):
            print(f"  {nm:18s} {fmt_iv(intervals(wfd[m], wc, wb))}")
        tb, tc = res["tp_base", None], res["tp_C", None]
        print(f"\n-- two_part_v3 frozen (not judged): base MSE {mse_of(d, tb):.4f}, C MSE {mse_of(d, tc):.4f}")
        print(f"  C - base {fmt_iv(intervals(d, tc, tb))}")
        e = d["decision_gw"] <= EARLY_GW
        for nm, m in ((f"decision_gw<={EARLY_GW}", e), (f"decision_gw>{EARLY_GW}", ~e)):
            print(f"  {nm:18s} {fmt_iv(intervals(d[m], tc, tb))}")
    print(f"\nrun time {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
