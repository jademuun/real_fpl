"""Task 003b, step 1: does telling the v2 models about his last match make them better?

Run:  uv run python scripts/experiment_last_match.py [TRAIN_REPORT] [--test]

TRAIN_REPORT is a saved `real-fpl train --no-write` output; base is checked against its
validation lines. Without --test the test season is never loaded, so the first run can only
show validation; --test scores the chosen variant (if any) on 2026-27 once.

Read-only (db.connect(readonly=True)): nothing is written to the database or anywhere else.
It reuses train.py's functions, so each variant is tuned exactly the way `train` tunes today
(sizes, loss and k chosen on the validation season, P's size on its log loss). The variants
differ only in the columns added to every fitted part of v2 (the trees, S and P):

    base         none                         (what `real-fpl train` does now)
    last         minutes_last
    last+streak  minutes_last, start_streak

The rule for keeping a variant was fixed in tasks/003b before any result on 2025-26 was seen
(see `judge`). The test season is only loaded if a variant passes it, and then it is scored
once, for the chosen variant and base, on the deadlines that are not kept unseen for 016a.
Nothing here may be re-tuned after seeing a result.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from real_fpl import db
from real_fpl.features.model_rows import FEATURES, FEATURES_EX_DC, FEATURES_LAST
from real_fpl.model import availability, train
from real_fpl.model.evaluate import SPLIT, bootstrap_mse_diff, log_loss, metrics

TRAIN_SEASONS = ("2024-25",)               # 016 tried adding 2023-24 and it failed its rule
VALIDATE = SPLIT["validate"][0]            # 2025-26: where the rule is judged
TEST = SPLIT["test"][0]                    # 2026-27: only touched if a variant passes
NEVER_TRAIN = "2022-23"                    # its starts and xG are 0 where really unknown
# Fixed, also if the script is run again later: matches from GW16 on are kept unseen for 016a.
TEST_LAST_GW = 15
VARIANTS = {"base": (), "last": ("minutes_last",), "last+streak": FEATURES_LAST}
JUDGED = ("trees_v2", "two_part_v2")
BIAS_LIMIT = 0.05                          # set after 016, before any 003b result
BIAS_SLACK = 0.02
POSITIONS = ("GKP", "DEF", "MID", "FWD")
GW_SPLIT = 19                              # reported, not judged: base's MID bias jumps here

# Every call of train.fit is recorded so the script can check, not assume, which columns
# the v2 models were fitted on.
FIT_CALLS: list[tuple[str, tuple[str, ...]]] = []
_real_fit = train.fit


def _recording_fit(df, params, target="points", features=FEATURES):
    FIT_CALLS.append((target, tuple(features)))
    return _real_fit(df, params, target=target, features=features)


train.fit = _recording_fit


def check_seasons(train_df: pd.DataFrame, seasons: tuple[str, ...], scored: str) -> None:
    """No training row from the season being scored, a later one, or 2022-23."""
    got = set(train_df["season"])
    assert got == set(seasons), f"training seasons {sorted(got)} != {seasons}"
    assert NEVER_TRAIN not in got, "2022-23 must never be trained on"
    assert all(s < scored for s in got), f"training rows from {scored} or later: {sorted(got)}"


def check_test_rows(test: pd.DataFrame) -> None:
    assert (test["season"] == TEST).all()
    assert (test["decision_gw"] <= TEST_LAST_GW).all(), "a 2026-27 row after decision_gw 15"
    assert (test["gameweek"] <= TEST_LAST_GW).all(), "a 2026-27 row after gameweek 15"


def tune(known: pd.DataFrame, val: pd.DataFrame, extra: tuple[str, ...]) -> dict:
    """The validation half of train.run() for the v2 models, with `extra` columns added."""
    tr = known[known["season"].isin(TRAIN_SEASONS)]
    check_seasons(tr, TRAIN_SEASONS, VALIDATE)
    val_played = (val["actual_minutes"] > 0).astype(int)
    p_models = {n: train.fit_played(tr, n, extra) for n in train.P_ITERS}
    p_val = {n: train.predict_played(m, val) for n, m in p_models.items()}
    p_iter = min(train.P_ITERS, key=lambda n: log_loss(val_played, p_val[n]))
    for n, m in p_models.items():
        assert set(extra) <= set(m.feature_names_in_), "P was not fitted with the extra columns"
    mark = len(FIT_CALLS)
    chosen_v2, grid, preds = train.choose_v2(tr, val, p_val[p_iter], extra)
    want = tuple(FEATURES_EX_DC) + tuple(extra)
    calls = FIT_CALLS[mark:]
    assert calls and all(t == "points_ex_dc" and f == want for t, f in calls), \
        "v2 trees/S must be fitted on points_ex_dc with FEATURES_EX_DC + the variant's columns"
    return {"extra": extra, "preds": preds, "p": p_val[p_iter], "p_iter": p_iter,
            "chosen_v2": chosen_v2, "grid": grid, "tr": tr}


def tune_v1_two_part(known: pd.DataFrame, val: pd.DataFrame, base: dict) -> dict:
    """two_part_v1 as train.run chooses it (S's size by the RMSE of P x S over all rows,
    P being base's). For step 2's switch from v1; not judged."""
    tr = base["tr"]
    best = None
    for params in train.GRID:
        s = train.fit_if_played(tr, params)
        p = train.two_part(base["p"], s, val)
        rmse = float(np.sqrt(np.mean((p - val["points"]) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, params, p, train.predict(s, val))
    return {"params": best[1], "pred": best[2], "s": best[3]}


def check_against_train(val: pd.DataFrame, base: dict, path: str) -> None:
    """Base's validation scores must equal `train --no-write`'s printed ones (3 decimals)."""
    import re
    line = re.compile(r"^\s*(.+?)\s+(trees_v2|two_part_v2)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")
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
            continue                    # a group this script doesn't report (h=0 is shared)
        r = ours[g, m]
        assert (int(n), round(r["rmse"], 3), round(r["poisson_dev"], 3), round(r["bias"], 3)) == \
               (int(n), float(rmse), float(dev), float(bias)), f"base != train on {g} {m}"
        seen += 1
    assert seen >= 2 * 5, f"only {seen} lines compared"
    print(f"base == train's validation report on {seen} lines (n, RMSE, Poisson deviance, bias).")


def masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """evaluate.groups()' masks (all, regulars, positions, h=0) plus horizons 1 and 2, which are
    worked out here because adding them to groups() would change train's report."""
    out = {"all": pd.Series(True, index=df.index),
           "regulars (60+ min, last 4)": df["minutes_l4"] >= 60}
    out.update({p: df["position"] == p for p in POSITIONS})
    out.update({f"h={h}": df["horizon"] == h for h in (0, 1, 2)})
    return out


def score_rows(df, preds, models):
    for g, mask in masks(df).items():
        for m in models:
            ok = mask & preds[m].notna() & df["points"].notna()
            yield g, m, metrics(df.loc[ok, "points"], preds[m][ok])


def score_table(df, preds, models) -> pd.DataFrame:
    t = pd.DataFrame([{"group": g, "model": m, **r} for g, m, r in score_rows(df, preds, models)])
    t["mse"] = t["rmse"] ** 2
    return t[["group", "model", "n", "rmse", "mse", "poisson_dev", "bias"]]


def diff_table(df, new, base, models) -> pd.DataFrame:
    rows = []
    for g, mask in masks(df).items():
        for m in models:
            d, lo, hi = bootstrap_mse_diff(df.loc[mask, "opta_code"], df.loc[mask, "points"],
                                           new[m][mask], base[m][mask])
            rows.append({"group": g, "model": m, "n": int(mask.sum()),
                         "mse_diff": d, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def bootstrap_bias_diff(players, p_new, p_base, draws=1000, seed=0, level=0.95):
    """Change in mean prediction (= change in bias, the outcome cancels) with a bootstrap
    interval that resamples players, in the same way as bootstrap_mse_diff."""
    d = np.asarray(p_new, float) - np.asarray(p_base, float)
    codes, _ = pd.factorize(np.asarray(players))
    k = codes.max() + 1
    d_sum = np.bincount(codes, weights=d, minlength=k)
    n_rows = np.bincount(codes, minlength=k).astype(float)
    picks = np.random.default_rng(seed).integers(0, k, size=(draws, k))
    diffs = d_sum[picks].sum(axis=1) / n_rows[picks].sum(axis=1)
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.mean()), float(lo), float(hi)


def p_scores(val: pd.DataFrame, p: pd.Series) -> pd.DataFrame:
    y = (val["actual_minutes"] > 0).astype(int)
    rows = []
    for label, m in (("all rows", pd.Series(True, index=val.index)), ("minutes_l4 > 0", val["minutes_l4"] > 0)):
        rows.append({"rows": label, "n": int(m.sum()), "log_loss": log_loss(y[m], p[m]),
                     "auc": float(roc_auc_score(y[m], p[m]))})
    return pd.DataFrame(rows)


def plays_scores(val, preds_if_plays: dict[str, pd.Series]) -> pd.DataFrame:
    """"Points if he plays" scored alone, on rows with actual_minutes > 0."""
    played = val["actual_minutes"] > 0
    rows = []
    for g, mask in [("all", pd.Series(True, index=val.index))] + [(p, val["position"] == p) for p in POSITIONS]:
        m = mask & played & val["points"].notna()
        for name, s in preds_if_plays.items():
            e = s[m] - val.loc[m, "points"]
            rows.append({"group": g, "model": name, "n": int(m.sum()),
                         "mse": float((e ** 2).mean()), "bias": float(e.mean())})
    return pd.DataFrame(rows)


def judge(val: pd.DataFrame, base: dict, var: dict) -> dict:
    """The rule from tasks/003b, as written. Nothing here is tuned."""
    y = val["points"]
    d, lo, hi = bootstrap_mse_diff(val["opta_code"], y, var["preds"]["trees_v2"], base["preds"]["trees_v2"])
    line1 = bool(d < 0 and hi < 0)
    mse = {(v, m): float(np.mean((r["preds"][m] - y) ** 2))
           for v, r in (("base", base), ("var", var)) for m in JUDGED}
    line2 = round(mse["var", "two_part_v2"], 3) <= round(mse["base", "two_part_v2"], 3)
    biases, line3 = {}, True
    for pos in POSITIONS:
        m = val["position"] == pos
        b = {v: float((r["preds"]["trees_v2"][m] - y[m]).mean()) for v, r in (("base", base), ("var", var))}
        ok = abs(b["var"]) <= BIAS_LIMIT or abs(b["var"]) <= abs(b["base"]) + BIAS_SLACK
        biases[pos] = (b["base"], b["var"], ok)
        line3 &= ok
    return {"diff": (d, lo, hi), "line1": line1, "mse": mse, "line2": line2,
            "biases": biases, "line3": line3, "passed": bool(line1 and line2 and line3)}


def streak_adds(val, last: dict, streak: dict) -> dict:
    """Does last+streak beat `last` as the rule's choice step asks? It must have a lower MSE with
    the whole interval below 0 for trees_v2 OR two_part_v2, and not a higher one with the whole
    interval above 0 for the other."""
    out = {}
    for m in JUDGED:
        out[m] = bootstrap_mse_diff(val["opta_code"], val["points"], streak["preds"][m], last["preds"][m])
    better = {m: out[m][0] < 0 and out[m][2] < 0 for m in JUDGED}
    worse = {m: out[m][0] > 0 and out[m][1] > 0 for m in JUDGED}
    ok = (better["trees_v2"] and not worse["two_part_v2"]) or (better["two_part_v2"] and not worse["trees_v2"])
    return {"diffs": out, "better": better, "worse": worse, "ok": bool(ok)}


def print_judge(label: str, j: dict) -> None:
    d, lo, hi = j["diff"]
    print(f"\n{label}")
    print(f"1. trees_v2 MSE: base {j['mse']['base', 'trees_v2']:.4f}, variant {j['mse']['var', 'trees_v2']:.4f}; "
          f"variant - base {d:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}]: {'PASS' if j['line1'] else 'FAIL'}")
    print(f"2. two_part_v2 MSE: base {j['mse']['base', 'two_part_v2']:.4f}, variant "
          f"{j['mse']['var', 'two_part_v2']:.4f} (compared to 3 decimals): {'PASS' if j['line2'] else 'FAIL'}")
    print(f"3. trees_v2 bias per position, size <= {BIAS_LIMIT} or <= base's + {BIAS_SLACK}:")
    for pos, (b, v, ok) in j["biases"].items():
        print(f"     {pos}: base {b:+.4f}, variant {v:+.4f}  {'ok' if ok else 'OUTSIDE'}")
    print(f"   {'PASS' if j['line3'] else 'FAIL'}")
    print(f"   -> {'PASSES' if j['passed'] else 'FAILS'} validation.")


def report_validation(val, known, base, v1, results) -> None:
    print(f"Validation ({VALIDATE}): n={len(val)}, players={val['opta_code'].nunique()}; "
          f"trained on {', '.join(TRAIN_SEASONS)} (n train={len(base['tr'])})")
    ref = {m: base["preds"][m] for m in JUDGED}
    for label, r in results.items():
        print(f"\n=== {label}: extra columns {r['extra'] or 'none'} ===")
        print(score_table(val, r["preds"], JUDGED).round(4).to_string(index=False))
        for v, c in r["chosen_v2"].items():
            print(f"chosen {v}: {c['params']}, k={c['k']}")
        print(f"P(plays): {r['p_iter']} iterations")
        print(p_scores(val, r["p"]).round(4).to_string(index=False))
        if label != "base":
            print(f"\n{label} - base, MSE difference with 95% player bootstrap (1000 draws, seed 0):")
            print(diff_table(val, r["preds"], ref, JUDGED).round(4).to_string(index=False))
    print("\n=== two_part_v1 (for step 2's switch; not judged) ===")
    print(score_table(val, {"two_part_v1": v1["pred"]}, ("two_part_v1",)).round(4).to_string(index=False))
    print(f"chosen two_part_v1: {v1['params']}")

    print("\n=== trees_v2 bias per position: change from base, 95% player bootstrap (reported, not judged) ===")
    rows = []
    for label, r in results.items():
        if label == "base":
            continue
        for pos in POSITIONS:
            m = val["position"] == pos
            d, lo, hi = bootstrap_bias_diff(val.loc[m, "opta_code"], r["preds"]["trees_v2"][m],
                                            base["preds"]["trees_v2"][m])
            rows.append({"variant": label, "position": pos, "n": int(m.sum()),
                         "players": val.loc[m, "opta_code"].nunique(),
                         "bias_base": float((base["preds"]["trees_v2"][m] - val.loc[m, "points"]).mean()),
                         "bias_var": float((r["preds"]["trees_v2"][m] - val.loc[m, "points"]).mean()),
                         "change": d, "lo": lo, "hi": hi})
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print(f"\n=== trees_v2 bias per position, decision_gw <= {GW_SPLIT} and after (reported, not judged) ===")
    rows = []
    for label, r in results.items():
        for part, m0 in ((f"<= {GW_SPLIT}", val["decision_gw"] <= GW_SPLIT), (f"> {GW_SPLIT}", val["decision_gw"] > GW_SPLIT)):
            for pos in POSITIONS:
                m = m0 & (val["position"] == pos)
                rows.append({"variant": label, "decision_gw": part, "position": pos, "n": int(m.sum()),
                             "bias": float((r["preds"]["trees_v2"][m] - val.loc[m, "points"]).mean())})
    print(pd.DataFrame(rows).pivot_table(index=["variant", "decision_gw"], columns="position",
                                         values="bias").round(4)[list(POSITIONS)].to_string())
    print(pd.DataFrame(rows).query("variant == 'base'").pivot_table(
        index="decision_gw", columns="position", values="n")[list(POSITIONS)].to_string())

    print("\n=== points if he plays, scored alone on rows with actual_minutes > 0 (step 2; not judged) ===")
    s_if = {"S v1": v1["s"]}
    for label, r in results.items():
        c = r["chosen_v2"]["two_part_v2"]
        s_ex = train.predict(train.fit_ex_dc(r["tr"][r["tr"]["actual_minutes"] > 0], c["params"], r["extra"]), val)
        s_if[f"{label}: S ex DC + DC"] = s_ex + train.DC_POINTS * train.dc_rate(val, c["k"])
    print(plays_scores(val, s_if).round(4).to_string(index=False))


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
        out[label] = train.predict_v2(tv, test, p_test, r["chosen_v2"], r["extra"])["trees_v2"]
    y = test["points"]
    print(f"\n=== TEST SEASON {TEST}, decision_gw and gameweek <= {TEST_LAST_GW}: n={len(test)}, "
          f"players={test['opta_code'].nunique()}; trees_v2 trained on {', '.join(want)} ===")
    # a. all rows
    d, lo, hi = bootstrap_mse_diff(test["opta_code"], y, out[var_label], out["base"])
    for label in ("base", var_label):
        print(f"  a. {label}: MSE {np.mean((out[label] - y) ** 2):.4f}")
    print(f"  a. {var_label} - base: {d:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}]")
    dropped_a = d > 0 and lo > 0
    # b. with FPL's flag, horizon 0, deadlines with a snapshot from before them
    snap = availability.chances(conn)
    gws = sorted(set(snap.loc[snap["season"] == TEST, "decision_gw"]) & set(test["decision_gw"]))
    mb = (test["horizon"] == 0) & test["decision_gw"].isin(gws)
    tb, yb = test[mb], y[mb]
    print(f"  b. deadlines used (decision_gw with a snapshot from before them): {gws}; "
          f"n={int(mb.sum())}, players={tb['opta_code'].nunique()}")
    flagged = {k: availability.factor(tb["chance_next"], tb["horizon"], tb["flag_status"]) * v[mb]
               for k, v in out.items()}
    d_b, lo_b, hi_b = bootstrap_mse_diff(tb["opta_code"], yb, flagged[var_label], flagged["base"])
    d_n, lo_n, hi_n = bootstrap_mse_diff(tb["opta_code"], yb, out[var_label][mb], out["base"][mb])
    for label in ("base", var_label):
        print(f"  b. {label}_avail: MSE {np.mean((flagged[label] - yb) ** 2):.4f}"
              f"   (without the flag: {np.mean((out[label][mb] - yb) ** 2):.4f})")
    print(f"  b. trees_v2_avail, {var_label} - base: {d_b:+.4f}, 95% interval [{lo_b:+.4f}, {hi_b:+.4f}]")
    print(f"  b. same rows WITHOUT the flag (trees_v2), {var_label} - base: "
          f"{d_n:+.4f}, 95% interval [{lo_n:+.4f}, {hi_n:+.4f}]")
    if d_b >= 0:
        print("  NOTE: b's difference is 0 or above: say so first in the write-up.")
    dropped_b = d_b > 0 and lo_b > 0
    print(f"  dropped by a: {dropped_a}; dropped by b: {dropped_b}")
    return bool(dropped_a or dropped_b)


def main() -> None:
    pd.set_option("display.width", 220)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run_test = "--test" in sys.argv
    train_report = args[0] if args else None
    conn = db.connect(readonly=True)
    # Only up to the validation season: the test season is not loaded unless a variant passes.
    seasons = TRAIN_SEASONS + (VALIDATE,)
    df = train.load(conn, seasons=seasons)
    assert set(df["season"]) == set(seasons), sorted(set(df["season"]))
    known = df[df["points"].notna()]
    val = known[known["season"] == VALIDATE]
    results = {"base": tune(known, val, VARIANTS["base"])}
    if train_report:
        check_against_train(val, results["base"], train_report)
    else:
        print("WARNING: no train report given; base was not checked against `train`.")
    for label in ("last", "last+streak"):
        results[label] = tune(known, val, VARIANTS[label])
    v1 = tune_v1_two_part(known, val, results["base"])
    report_validation(val, known, results["base"], v1, results)

    print("\nTHE RULE (fixed in tasks/003b before any result on 2025-26)")
    verdict = {}
    for label in ("last", "last+streak"):
        verdict[label] = judge(val, results["base"], results[label])
        print_judge(f"-- {label}", verdict[label])
    extra = streak_adds(val, results["last"], results["last+streak"])
    print("\nlast+streak - last (MSE, 95% interval):")
    for m, (d, lo, hi) in extra["diffs"].items():
        print(f"   {m}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"   streak adds on top of last (better on one, not clearly worse on the other): {extra['ok']}")

    chosen = None
    if verdict["last"]["passed"]:
        chosen = "last"
        if verdict["last+streak"]["passed"] and extra["ok"]:
            chosen = "last+streak"
    elif verdict["last+streak"]["passed"]:
        chosen = "last+streak"
    print(f"\nChosen variant: {chosen}")
    if chosen is None:
        print("No variant passes validation. The test season was not loaded or scored.")
        return
    if not run_test:
        print("(no --test: the test season was not loaded.)")
        return
    test_check(conn, results["base"], chosen, results[chosen])


if __name__ == "__main__":
    main()
