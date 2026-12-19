"""Task 005, step 1: do schedule-adjusted club ratings make the v3 models better?

Run:
  uv run python scripts/experiment_ratings.py --grid
  uv run python scripts/experiment_ratings.py TRAIN_REPORT [--test]

--grid       choose k and rho on 2024-25 team xG only (the Poisson deviance of the ratings' own xG
             predictions, next to the "plain averages" reference). Loads 2023-24 and 2024-25 only.
             The winning pair is then written into transform/ratings.py as constants.
TRAIN_REPORT a saved `real-fpl train --no-write` output from BEFORE task 005; base is checked
             against its validation lines.
--test       if (and only if) B passes the rule on validation, score B and base once on 2026-27.
             Without it, or when B fails, the test season is never loaded.

Read-only (db.connect(readonly=True)): nothing is written to the database or anywhere else. It
reuses train.py's functions, so each variant is tuned exactly the way `train` tunes v3 today
(sizes, loss and k chosen on the validation season, P's size on its log loss). The variants differ
only in the columns added to every fitted part of v3 (the trees, S and P) on top of V3_EXTRA:

    base   none                         (what `real-fpl train` does now)
    A      team_att, team_def, opp_att, opp_def        for learning only
    B      match_xg_for, match_xg_against              the only one that can ship
    C      the same two, from plain averages           for learning only

THE RULE was fixed in tasks/005 before any result on 2025-26 was seen (see `judge`). Nothing here
may be re-tuned after seeing a result.
"""

from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from real_fpl import db
from real_fpl.features.model_rows import (
    FEATURES, FEATURES_EX_DC, FEATURES_MATCH_XG, FEATURES_MATCH_XG_PLAIN, FEATURES_RATINGS)
from real_fpl.model import availability, train
from real_fpl.model.evaluate import SPLIT, bootstrap_mse_diff, log_loss, metrics, poisson_deviance
from real_fpl.transform import ratings

TRAIN_SEASONS = ("2024-25",)
VALIDATE = SPLIT["validate"][0]            # 2025-26: where the rule is judged
TEST = SPLIT["test"][0]                    # 2026-27: only touched if B passes
NEVER_TRAIN = ("2022-23", "2023-24")       # 2022-23: xG is fake zeros; 2023-24: ratings warm-up only
# Fixed, also if the script is run again later: matches from GW16 on are kept unseen for 016a.
TEST_LAST_GW = 15
V3 = train.V3_EXTRA
VARIANTS = {"base": V3, "A": V3 + FEATURES_RATINGS, "B": V3 + FEATURES_MATCH_XG,
            "C": V3 + FEATURES_MATCH_XG_PLAIN}
JUDGED = (train.TREES_V3, train.TWO_PART_V3)
BIAS_LIMIT = 0.05                          # 003b's limit
BIAS_SLACK = 0.02
POSITIONS = ("GKP", "DEF", "MID", "FWD")
GW_SPLIT = 12                              # reported next to the rule: early gameweeks vs the rest
GRID_K = (2, 4, 6, 10, 15, 25)
GRID_RHO = (0.5, 0.75, 1.0)

# One row per club per settled league match, as model_rows' team_match makes it (the same
# "settled" test, the same xG sum), for the ratings. Seasons are passed in so that --grid can
# stay clear of 2025-26.
SIDES_SQL = """
WITH settled AS (
    SELECT f.season, f.fpl_fixture_id FROM fixtures f
    JOIN (SELECT season, fpl_fixture_id FROM player_gw GROUP BY 1, 2 HAVING SUM(minutes) > 0) m
      USING (season, fpl_fixture_id)
    WHERE f.finished = 1),
txg AS (
    SELECT g.season, g.fpl_fixture_id,
           CASE WHEN g.was_home = 1 THEN f.team_h ELSE f.team_a END AS team,
           SUM(g.expected_goals) AS xg
    FROM player_gw g JOIN fixtures f USING (season, fpl_fixture_id)
    WHERE g.season = ANY(%(seasons)s) GROUP BY 1, 2, 3)
SELECT f.season, f.fpl_fixture_id, f.gameweek, f.team_h AS team, f.team_a AS opp, 1 AS is_home,
       x.xg::double precision AS xg_for
FROM fixtures f JOIN settled s USING (season, fpl_fixture_id)
LEFT JOIN txg x ON x.season = f.season AND x.fpl_fixture_id = f.fpl_fixture_id AND x.team = f.team_h
WHERE f.season = ANY(%(seasons)s)
UNION ALL
SELECT f.season, f.fpl_fixture_id, f.gameweek, f.team_a, f.team_h, 0, x.xg::double precision
FROM fixtures f JOIN settled s USING (season, fpl_fixture_id)
LEFT JOIN txg x ON x.season = f.season AND x.fpl_fixture_id = f.fpl_fixture_id AND x.team = f.team_a
WHERE f.season = ANY(%(seasons)s)
"""


def load_sides(conn, seasons: tuple[str, ...]):
    sides = db.read_df(conn, SIDES_SQL, {"seasons": list(seasons)})
    assert set(sides["season"]) <= set(seasons), "loaded a season that was not asked for"
    teams = db.read_df(conn, "SELECT season, fpl_team_id AS team, pl_team_id, name FROM teams "
                             "WHERE season = ANY(%s)", (list(seasons),))
    return sides, teams


def all_deadlines(sides: pd.DataFrame) -> pd.DataFrame:
    """t = 2 .. one past the last gameweek (the last is the season's final ratings)."""
    rows = [(s, t) for s, g in sides.groupby("season") for t in range(2, int(g["gameweek"].max()) + 2)]
    return pd.DataFrame(rows, columns=["season", "t"])


# ---------------------------------------------------------------------------------------------
# choosing k and rho: 2024-25 team xG only
# ---------------------------------------------------------------------------------------------

def plain_predictions(sides: pd.DataFrame, rt: pd.DataFrame, season: str) -> pd.Series:
    """C's formula for every side of `season` (gameweek >= 2): the club's season-to-date average
    xG for x the opponent's average against, over mu, x H (or 1/H). Same mu and H as the ratings
    at that deadline; NaN where an average doesn't exist yet. Indexed like `sides`."""
    s = sides[sides["season"] == season].dropna(subset=["xg_for"])
    out = pd.Series(np.nan, index=sides.index)
    for t in sorted(s.loc[s["gameweek"] >= 2, "gameweek"].unique()):
        before = s[s["gameweek"] < t]
        avg_for = before.groupby("team")["xg_for"].mean()
        avg_against = before.groupby("opp")["xg_for"].mean()
        now = s[s["gameweek"] == t]
        lv = rt[rt["t"] == t].drop_duplicates("t")
        if lv.empty:
            continue
        mu, h = float(lv["mu"].iloc[0]), float(lv["home"].iloc[0])
        side = np.where(now["is_home"] == 1, h, 1 / h)
        out.loc[now.index] = (mu * (now["team"].map(avg_for) / mu) * (now["opp"].map(avg_against) / mu) * side)
    return out


def grid(conn) -> None:
    seasons = ("2023-24", "2024-25")
    sides, teams = load_sides(conn, seasons)
    assert VALIDATE not in set(sides["season"]) and TEST not in set(sides["season"])
    target = "2024-25"
    ts = all_deadlines(sides)
    ts = ts[ts["season"] == target]
    rows, ref = [], None
    for k in GRID_K:
        for rho in GRID_RHO:
            rt = ratings.rate_seasons(sides, teams, ts, k=k, rho=rho)
            rt = rt[rt["season"] == target]
            s = sides[(sides["season"] == target) & (sides["gameweek"] >= 2)].dropna(subset=["xg_for"])
            m = (s.merge(rt[["t", "team", "att", "mu", "home"]], left_on=["gameweek", "team"], right_on=["t", "team"])
                  .merge(rt[["t", "team", "def"]].rename(columns={"team": "opp"}), left_on=["gameweek", "opp"],
                         right_on=["t", "opp"]))
            pred = ratings.expected_xg(m["att"], m["def"], m["mu"], m["home"], m["is_home"])
            if ref is None:
                plain = plain_predictions(sides, rt, target)
                key = ["fpl_fixture_id", "team"]
                p = s.assign(plain=plain.loc[s.index]).dropna(subset=["plain"])
                ref = p.set_index(key)
            mm = m.set_index(["fpl_fixture_id", "team"])
            common = mm.index.intersection(ref.index)
            if len(common) < len(mm):
                mm = mm.loc[common]
            pr = ratings.expected_xg(mm["att"], mm["def"], mm["mu"], mm["home"], mm["is_home"])
            rows.append({"k": k, "rho": rho, "n": len(mm),
                         "deviance": poisson_deviance(mm["xg_for"].to_numpy(), pr),
                         "plain": poisson_deviance(ref.loc[mm.index, "xg_for"].to_numpy(),
                                                   ref.loc[mm.index, "plain"].to_numpy())})
    g = pd.DataFrame(rows)
    print(f"Poisson deviance of the ratings' xG predictions, 2024-25, gameweek >= 2 "
          f"(ratings carried over from 2023-24); n per cell as shown")
    print(g.pivot(index="k", columns="rho", values="deviance").round(5).to_string())
    print(f"n = {sorted(set(g['n']))}; plain-averages reference (same rows): {g['plain'].iloc[0]:.5f}")
    best = g.loc[g["deviance"].idxmin()]
    print(f"\nLowest: k={int(best['k'])}, rho={best['rho']}, deviance {best['deviance']:.5f}")
    print(f"Constants in transform/ratings.py: K={ratings.K}, RHO={ratings.RHO}")


# ---------------------------------------------------------------------------------------------
# the experiment
# ---------------------------------------------------------------------------------------------

# Every call of train.fit is recorded so the script can check, not assume, which columns
# the v3 models were fitted on.
FIT_CALLS: list[tuple[str, tuple[str, ...]]] = []
_real_fit = train.fit


def _recording_fit(df, params, target="points", features=FEATURES):
    FIT_CALLS.append((target, tuple(features)))
    return _real_fit(df, params, target=target, features=features)


train.fit = _recording_fit


def check_seasons(train_df: pd.DataFrame, seasons: tuple[str, ...], scored: str) -> None:
    """No training row from the season being scored, a later one, 2022-23 or 2023-24."""
    got = set(train_df["season"])
    assert got == set(seasons), f"training seasons {sorted(got)} != {seasons}"
    assert not got & set(NEVER_TRAIN), f"never train on {NEVER_TRAIN}: {sorted(got)}"
    assert all(s < scored for s in got), f"training rows from {scored} or later: {sorted(got)}"


def check_test_rows(test: pd.DataFrame) -> None:
    assert (test["season"] == TEST).all()
    assert (test["decision_gw"] <= TEST_LAST_GW).all(), "a 2026-27 row after decision_gw 15"
    assert (test["gameweek"] <= TEST_LAST_GW).all(), "a 2026-27 row after gameweek 15"


def tune(known: pd.DataFrame, val: pd.DataFrame, extra: tuple[str, ...]) -> dict:
    """The validation half of train.run() for the v3 models, with `extra` columns added."""
    tr = known[known["season"].isin(TRAIN_SEASONS)]
    check_seasons(tr, TRAIN_SEASONS, VALIDATE)
    val_played = (val["actual_minutes"] > 0).astype(int)
    p_models = {n: train.fit_played(tr, n, extra) for n in train.P_ITERS}
    p_val = {n: train.predict_played(m, val) for n, m in p_models.items()}
    p_iter = min(train.P_ITERS, key=lambda n: log_loss(val_played, p_val[n]))
    for n, m in p_models.items():
        assert set(extra) <= set(m.feature_names_in_), "P was not fitted with the extra columns"
    mark = len(FIT_CALLS)
    chosen, grid_df, preds = train.choose_dc(tr, val, p_val[p_iter], extra)
    want = tuple(FEATURES_EX_DC) + tuple(extra)
    calls = FIT_CALLS[mark:]
    assert calls and all(t == "points_ex_dc" and f == want for t, f in calls), \
        "v3 trees/S must be fitted on points_ex_dc with FEATURES_EX_DC + V3_EXTRA + the variant's columns"
    return {"extra": extra, "preds": preds, "p": p_val[p_iter], "p_iter": p_iter,
            "chosen_v3": chosen, "grid": grid_df, "tr": tr}


def check_against_train(val: pd.DataFrame, base: dict, path: str) -> None:
    """Base's validation scores must equal `train --no-write`'s printed ones (3 decimals)."""
    line = re.compile(r"^\s*(.+?)\s+(trees_v3|two_part_v3)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")
    ours = {(g, m): r for g, m, r in score_rows(val, base["preds"], JUDGED)}
    seen = 0
    for text in open(path):
        if text.startswith("chosen:"):
            break
        mt = line.match(text)
        if not mt:
            continue
        g, m, n, rmse, dev, _corr, bias, _mae = mt.groups()
        if (g, m) not in ours:
            continue                    # a group this script doesn't report
        r = ours[g, m]
        assert (int(n), round(r["rmse"], 3), round(r["poisson_dev"], 3), round(r["bias"], 3)) == \
               (int(n), float(rmse), float(dev), float(bias)), f"base != train on {g} {m}"
        seen += 1
    assert seen >= 12, f"only {seen} lines compared"
    print(f"base == train's validation report on {seen} lines (n, RMSE, Poisson deviance, bias).")


def masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """evaluate.groups()' masks (all, regulars, positions) plus every horizon and the two halves
    of the decision gameweeks, which are worked out here because adding them to groups() would
    change train's report."""
    out = {"all": pd.Series(True, index=df.index),
           "regulars (60+ min, last 4)": df["minutes_l4"] >= 60}
    out.update({p: df["position"] == p for p in POSITIONS})
    out.update({f"h={h}": df["horizon"] == h for h in (0, 1, 2)})
    out[f"decision_gw <= {GW_SPLIT}"] = df["decision_gw"] <= GW_SPLIT
    out[f"decision_gw > {GW_SPLIT}"] = df["decision_gw"] > GW_SPLIT
    return out


def match_key(df: pd.DataFrame) -> pd.Series:
    """The predicted match, (season, fpl_fixture_id), as one label per row."""
    return df["season"].astype(str) + "|" + df["fpl_fixture_id"].astype(str)


def score_rows(df, preds, models):
    for g, mask in masks(df).items():
        for m in models:
            ok = mask & preds[m].notna() & df["points"].notna()
            yield g, m, metrics(df.loc[ok, "points"], preds[m][ok])


def score_table(df, preds, models) -> pd.DataFrame:
    t = pd.DataFrame([{"group": g, "model": m, **r} for g, m, r in score_rows(df, preds, models)])
    t["mse"] = t["rmse"] ** 2
    return t[["group", "model", "n", "rmse", "mse", "poisson_dev", "bias"]]


def intervals(df, mask, new, base):
    """MSE(new) - MSE(base) with the two 95% intervals: by player, and by match."""
    y = df.loc[mask, "points"]
    d, lo_p, hi_p = bootstrap_mse_diff(df.loc[mask, "opta_code"], y, new[mask], base[mask])
    d2, lo_m, hi_m = bootstrap_mse_diff(match_key(df)[mask], y, new[mask], base[mask])
    assert d == d2
    return d, lo_p, hi_p, lo_m, hi_m


def diff_table(df, new, base, models) -> pd.DataFrame:
    rows = []
    for g, mask in masks(df).items():
        for m in models:
            d, lo_p, hi_p, lo_m, hi_m = intervals(df, mask, new[m], base[m])
            rows.append({"group": g, "model": m, "n": int(mask.sum()),
                         "players": df.loc[mask, "opta_code"].nunique(),
                         "matches": match_key(df)[mask].nunique(), "mse_diff": d,
                         "player_lo": lo_p, "player_hi": hi_p, "match_lo": lo_m, "match_hi": hi_m})
    return pd.DataFrame(rows)


def p_scores(val: pd.DataFrame, p: pd.Series) -> pd.DataFrame:
    y = (val["actual_minutes"] > 0).astype(int)
    rows = []
    for label, m in (("all rows", pd.Series(True, index=val.index)), ("minutes_l4 > 0", val["minutes_l4"] > 0)):
        rows.append({"rows": label, "n": int(m.sum()), "log_loss": log_loss(y[m], p[m]),
                     "auc": float(roc_auc_score(y[m], p[m]))})
    return pd.DataFrame(rows)


def judge(val: pd.DataFrame, base: dict, var: dict) -> dict:
    """The rule from tasks/005, as written. Nothing here is tuned."""
    y = val["points"]
    everyone = pd.Series(True, index=val.index)
    d, lo_p, hi_p, lo_m, hi_m = intervals(val, everyone, var["preds"][train.TREES_V3],
                                          base["preds"][train.TREES_V3])
    line1 = bool(d < 0 and hi_p < 0 and hi_m < 0)
    mse = {(v, m): float(np.mean((r["preds"][m] - y) ** 2))
           for v, r in (("base", base), ("var", var)) for m in JUDGED}
    line2 = round(mse["var", train.TWO_PART_V3], 3) <= round(mse["base", train.TWO_PART_V3], 3)
    biases, line3 = {}, True
    for pos in POSITIONS:
        m = val["position"] == pos
        b = {v: float((r["preds"][train.TREES_V3][m] - y[m]).mean()) for v, r in (("base", base), ("var", var))}
        ok = abs(b["var"]) <= BIAS_LIMIT or abs(b["var"]) <= abs(b["base"]) + BIAS_SLACK
        biases[pos] = (b["base"], b["var"], ok)
        line3 &= ok
    return {"diff": (d, lo_p, hi_p, lo_m, hi_m), "line1": line1, "mse": mse, "line2": line2,
            "biases": biases, "line3": line3, "passed": bool(line1 and line2 and line3)}


def print_judge(label: str, j: dict) -> None:
    d, lo_p, hi_p, lo_m, hi_m = j["diff"]
    t, tp = train.TREES_V3, train.TWO_PART_V3
    print(f"\n{label}")
    print(f"1. {t} MSE: base {j['mse']['base', t]:.4f}, variant {j['mse']['var', t]:.4f}; variant - base {d:+.4f}, "
          f"95% by player [{lo_p:+.4f}, {hi_p:+.4f}], by match [{lo_m:+.4f}, {hi_m:+.4f}] "
          f"(both wholly below 0): {'PASS' if j['line1'] else 'FAIL'}")
    print(f"2. {tp} MSE: base {j['mse']['base', tp]:.4f}, variant {j['mse']['var', tp]:.4f} "
          f"(compared to 3 decimals): {'PASS' if j['line2'] else 'FAIL'}")
    print(f"3. {t} bias per position, size <= {BIAS_LIMIT} or <= base's + {BIAS_SLACK}:")
    for pos, (b, v, ok) in j["biases"].items():
        print(f"     {pos}: base {b:+.4f}, variant {v:+.4f}  {'ok' if ok else 'OUTSIDE'}")
    print(f"   {'PASS' if j['line3'] else 'FAIL'}")
    print(f"   -> {'PASSES' if j['passed'] else 'FAILS'} validation.")


def sanity(conn) -> None:
    """Top and bottom clubs at the end of 2025-26, and mu and H per season (validation seasons
    only: the test season isn't loaded here)."""
    seasons = ("2023-24", "2024-25", VALIDATE)
    sides, teams = load_sides(conn, seasons)
    assert TEST not in set(sides["season"])
    rt = ratings.rate_seasons(sides, teams, all_deadlines(sides))
    end = rt[(rt["season"] == VALIDATE)]
    end = end[end["t"] == end["t"].max()].merge(
        teams[teams["season"] == VALIDATE][["team", "name"]], on="team")
    print(f"\n=== ratings after the whole of {VALIDATE} (t = {int(end['t'].iloc[0])}), K={ratings.K}, RHO={ratings.RHO} ===")
    for col in ("att", "def"):
        e = end.sort_values(col, ascending=False)[["name", col, "n_matches"]]
        print(f"top 5 by {col}:\n{e.head(5).round(3).to_string(index=False)}")
        print(f"bottom 5 by {col}:\n{e.tail(5).round(3).to_string(index=False)}")
    lv = rt.groupby(["season", "t"])[["mu", "home"]].first().reset_index()
    first, last = lv.groupby("season").first(), lv.groupby("season").last()
    print("\nmu (mean xG per side) and H per season: at GW2's deadline and after the whole season")
    print(pd.DataFrame({"mu_t2": first["mu"], "H_t2": first["home"], "mu_end": last["mu"],
                        "H_end": last["home"], "last_t": last["t"]}).round(4).to_string())
    # the script's ratings must be the ones build-features stored
    stored = db.read_df(conn, "SELECT season, t, team, att, def FROM team_ratings WHERE season = ANY(%s)",
                        (list(seasons),))
    both = rt.merge(stored, on=["season", "t", "team"], suffixes=("", "_db"))
    assert len(both) == len(stored) > 0
    err = max(float((both["att"] - both["att_db"]).abs().max()), float((both["def"] - both["def_db"]).abs().max()))
    assert err < 1e-6, f"script ratings differ from team_ratings by {err}"
    print(f"script's ratings == team_ratings in the database ({len(both)} rows, max difference {err:.1e}).")


def report_validation(val, base, results) -> None:
    print(f"Validation ({VALIDATE}): n={len(val)}, players={val['opta_code'].nunique()}, "
          f"matches={match_key(val).nunique()}; trained on {', '.join(TRAIN_SEASONS)} (n train={len(base['tr'])})")
    ref = {m: base["preds"][m] for m in JUDGED}
    for label, r in results.items():
        print(f"\n=== {label}: extra columns {r['extra']} ===")
        print(score_table(val, r["preds"], JUDGED).round(4).to_string(index=False))
        for v, c in r["chosen_v3"].items():
            print(f"chosen {v}: {c['params']}, k={c['k']}")
        print(f"P(plays): {r['p_iter']} iterations")
        print(p_scores(val, r["p"]).round(4).to_string(index=False))
        if label != "base":
            print(f"\n{label} - base, MSE difference with 95% intervals by player and by match (1000 draws, seed 0):")
            print(diff_table(val, r["preds"], ref, JUDGED).round(4).to_string(index=False))
    print("\nB - C (does the schedule adjustment + carry-over add anything over plain averages?):")
    print(diff_table(val, results["B"]["preds"], results["C"]["preds"], JUDGED).round(4).to_string(index=False))


def test_check(conn, base: dict, var_label: str, var: dict) -> bool:
    """Score `var` and base ONCE on 2026-27 (deadlines up to GW15), each trained on 2024-25 +
    2025-26 with the settings chosen on validation. Returns True if the variant is dropped."""
    seasons = TRAIN_SEASONS + (VALIDATE, TEST)
    df = train.load(conn, seasons=seasons)
    known = df[df["points"].notna()]
    test = known[(known["season"] == TEST) & (known["decision_gw"] <= TEST_LAST_GW)
                 & (known["gameweek"] <= TEST_LAST_GW)]
    check_test_rows(test)
    want = TRAIN_SEASONS + (VALIDATE,)
    tv = known[known["season"].isin(want)]
    check_seasons(tv, want, TEST)
    out = {}
    for label, r in (("base", base), (var_label, var)):
        p_test = train.predict_played(train.fit_played(tv, r["p_iter"], r["extra"]), test)
        out[label] = train.predict_dc(tv, test, p_test, r["chosen_v3"], r["extra"])[0][train.TREES_V3]
    y = test["points"]
    t = train.TREES_V3
    print(f"\n=== TEST SEASON {TEST}, decision_gw and gameweek <= {TEST_LAST_GW}: n={len(test)}, "
          f"players={test['opta_code'].nunique()}, matches={match_key(test).nunique()}; "
          f"{t} trained on {', '.join(want)} ===")
    everyone = pd.Series(True, index=test.index)
    d, lo_p, hi_p, lo_m, hi_m = intervals(test, everyone, out[var_label], out["base"])
    for label in ("base", var_label):
        print(f"  a. {label}: MSE {np.mean((out[label] - y) ** 2):.4f}")
    print(f"  a. {var_label} - base: {d:+.4f}, 95% by player [{lo_p:+.4f}, {hi_p:+.4f}], "
          f"by match [{lo_m:+.4f}, {hi_m:+.4f}]")
    dropped_a = bool(d > 0 and (lo_p > 0 or lo_m > 0))
    # b. with FPL's flag, horizon 0, deadlines with a snapshot from before them
    snap = availability.chances(conn)
    gws = sorted(set(snap.loc[snap["season"] == TEST, "decision_gw"]) & set(test["decision_gw"]))
    mb = (test["horizon"] == 0) & test["decision_gw"].isin(gws)
    tb = test[mb]
    print(f"  b. deadlines used (decision_gw with a snapshot from before them): {gws}; "
          f"n={int(mb.sum())}, players={tb['opta_code'].nunique()}, matches={match_key(tb).nunique()}")
    flagged = {k: availability.factor(tb["chance_next"], tb["horizon"], tb["flag_status"]) * v[mb]
               for k, v in out.items()}
    yb = y[mb]
    plain_mask = pd.Series(True, index=tb.index)
    tb = tb.assign(points=yb)
    fl = {k: pd.Series(v.to_numpy(), index=tb.index) for k, v in flagged.items()}
    nf = {k: v[mb] for k, v in out.items()}
    d_b, bp_lo, bp_hi, bm_lo, bm_hi = intervals(tb, plain_mask, fl[var_label], fl["base"])
    d_n, np_lo, np_hi, nm_lo, nm_hi = intervals(tb, plain_mask, nf[var_label], nf["base"])
    for label in ("base", var_label):
        print(f"  b. {label}_avail: MSE {np.mean((flagged[label] - yb) ** 2):.4f}"
              f"   (without the flag: {np.mean((out[label][mb] - yb) ** 2):.4f})")
    print(f"  b. trees_v3_avail, {var_label} - base: {d_b:+.4f}, 95% by player [{bp_lo:+.4f}, {bp_hi:+.4f}], "
          f"by match [{bm_lo:+.4f}, {bm_hi:+.4f}]")
    print(f"  b. same rows WITHOUT the flag (trees_v3), {var_label} - base: {d_n:+.4f}, "
          f"by player [{np_lo:+.4f}, {np_hi:+.4f}], by match [{nm_lo:+.4f}, {nm_hi:+.4f}]")
    if d_b >= 0:
        print("  NOTE: b's difference is 0 or above: say so first in the write-up.")
    dropped_b = bool(d_b > 0 and (bp_lo > 0 or bm_lo > 0))
    print(f"  dropped by a: {dropped_a}; dropped by b: {dropped_b}")
    return bool(dropped_a or dropped_b)


def main() -> None:
    pd.set_option("display.width", 220)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    conn = db.connect(readonly=True)
    if "--grid" in sys.argv:
        grid(conn)
        return
    train_report = args[0] if args else None
    # Only up to the validation season: the test season is not loaded unless B passes.
    seasons = TRAIN_SEASONS + (VALIDATE,)
    df = train.load(conn, seasons=seasons)
    assert set(df["season"]) == set(seasons), sorted(set(df["season"]))
    known = df[df["points"].notna()]
    val = known[known["season"] == VALIDATE]
    results = {label: tune(known, val, extra) for label, extra in VARIANTS.items()}
    if train_report:
        check_against_train(val, results["base"], train_report)
    else:
        print("WARNING: no train report given; base was not checked against `train`.")
    print(f"constants: K={ratings.K}, RHO={ratings.RHO}, K_LEAGUE={ratings.K_LEAGUE}")
    report_validation(val, results["base"], results)
    sanity(conn)

    print("\nTHE RULE (fixed in tasks/005 before any result on 2025-26)")
    verdict = {}
    for label in ("A", "B", "C"):
        verdict[label] = judge(val, results["base"], results[label])
        print_judge(f"-- {label}" + ("" if label == "B" else " (for learning; cannot ship in this task)"),
                    verdict[label])
    jb = {m: float(np.mean((results["B"]["preds"][m] - val["points"]) ** 2)) for m in JUDGED}
    jc = {m: float(np.mean((results["C"]["preds"][m] - val["points"]) ** 2)) for m in JUDGED}
    if jc[train.TREES_V3] <= jb[train.TREES_V3]:
        print("\nNOTE: C equals or beats B on trees_v3: write down 'plain xG matchups' as a follow-up idea.")
    print(f"\nB passes validation: {verdict['B']['passed']}")
    if not verdict["B"]["passed"]:
        print("B fails: the test season was not loaded or scored.")
        return
    if "--test" not in sys.argv:
        print("(no --test: the test season was not loaded.)")
        return
    test_check(conn, results["base"], "B", results["B"])


if __name__ == "__main__":
    main()
