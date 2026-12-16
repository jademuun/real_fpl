"""Task 016, step 1: does training on 2023-24 as well make predictions better?

Run:  uv run python scripts/experiment_seasons.py

Read-only (db.connect(readonly=True)): nothing is written to the database or anywhere else.
It reuses train.py's functions, so each variant is tuned exactly the way `train` tunes today
(sizes, loss and k chosen on the validation season); the only thing that differs between the
two variants is the list of training seasons:

    base   trained on 2024-25               (what `real-fpl train` does now)
    plus1  trained on 2023-24 + 2024-25

The rule for keeping plus1 was fixed in tasks/016 before any result was seen (see
`judge`); the veto on 2026-27 runs only if plus1 passes it. If plus1 fails, the test season
is not even loaded, so there is no way to look at it by accident.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from real_fpl import db
from real_fpl.model import train
from real_fpl.model.evaluate import SPLIT, bootstrap_mse_diff, log_loss, report
from real_fpl.features.model_rows import FEATURES_EX_DC

VALIDATE = SPLIT["validate"][0]            # 2025-26: the season both variants are scored on
TEST = SPLIT["test"][0]                    # 2026-27: only touched by the veto
VARIANTS = {"base": ("2024-25",), "plus1": ("2023-24", "2024-25")}
NEVER_TRAIN = "2022-23"                    # its starts and xG are 0 where really unknown
JUDGED = ("trees_v2", "two_part_v2")
SHOWN = JUDGED + ("trees_v1",)             # v1 is reported for comparison, not judged
BIAS_LIMIT = 0.05
POSITIONS = ("GKP", "DEF", "MID", "FWD")

# train.fit_ex_dc calls train.fit; recording its calls lets the script check, rather than
# assume, that the v2 trees and S are fitted on points_ex_dc with FEATURES_EX_DC.
FIT_CALLS: list[tuple[str, tuple[str, ...]]] = []
_real_fit = train.fit


def _recording_fit(df, params, target="points", features=train.FEATURES):
    FIT_CALLS.append((target, tuple(features)))
    return _real_fit(df, params, target=target, features=features)


train.fit = _recording_fit


def check_seasons(train_df: pd.DataFrame, seasons: tuple[str, ...], scored: str) -> None:
    """No training row from the season being scored, a later one, or 2022-23."""
    got = set(train_df["season"])
    assert got == set(seasons), f"training seasons {sorted(got)} != {seasons}"
    assert NEVER_TRAIN not in got, "2022-23 must never be trained on"
    assert all(s < scored for s in got), f"training rows from {scored} or later: {sorted(got)}"


def check_dc_separate(known: pd.DataFrame) -> None:
    """DC points began in 2025-26: the older seasons must hold none, so v2 learns from them
    without any DC points in the target."""
    old = known[known["season"].isin(("2023-24", "2024-25"))]
    assert len(old) > 0
    assert (old["points_ex_dc"] == old["points"]).all(), "DC points found in 2023-24/2024-25"
    assert (old["dc_hits"].fillna(0) == 0).all(), "dc_hits found in 2023-24/2024-25"


def tune(known: pd.DataFrame, seasons: tuple[str, ...], val: pd.DataFrame) -> dict:
    """The validation half of train.run(), for training seasons `seasons`. Copied step for
    step (same order, same choices) so the base variant reproduces train's report exactly."""
    tr = known[known["season"].isin(seasons)]
    check_seasons(tr, seasons, VALIDATE)
    preds = {}
    for params in train.GRID:
        preds[train.name(params)] = train.predict(train.fit(tr, params), val)
    val_played = (val["actual_minutes"] > 0).astype(int)
    p_models = {n: train.fit_played(tr, n) for n in train.P_ITERS}
    p_val = {n: train.predict_played(m, val) for n, m in p_models.items()}
    p_iter = min(train.P_ITERS, key=lambda n: log_loss(val_played, p_val[n]))
    tp_names = {}
    for params in train.GRID:
        tp_names[train.two_part_name(params)] = params
        preds[train.two_part_name(params)] = train.two_part(
            p_val[p_iter], train.fit_if_played(tr, params), val)
    rep = report(val, preds)
    allr = rep[rep.group == "all"].set_index("model")
    tree_names = [train.name(p) for p in train.GRID]
    chosen = train.GRID[tree_names.index(allr.loc[tree_names, "rmse"].idxmin())]
    chosen_s = tp_names[allr.loc[list(tp_names), "rmse"].idxmin()]
    preds[train.TREES_VERSION] = preds[train.name(chosen)]
    preds[train.TWO_PART_VERSION] = preds[train.two_part_name(chosen_s)]
    mark = len(FIT_CALLS)
    chosen_v2, grid, v2_val = train.choose_v2(tr, val, p_val[p_iter])
    v2_calls = FIT_CALLS[mark:]
    assert v2_calls and all(t == "points_ex_dc" and f == FEATURES_EX_DC for t, f in v2_calls), \
        "v2 trees/S must be fitted on points_ex_dc with FEATURES_EX_DC"
    preds.update(v2_val)
    return {"seasons": seasons, "preds": preds, "p_iter": p_iter, "chosen": chosen,
            "chosen_s": chosen_s, "chosen_v2": chosen_v2, "grid": grid,
            "p_logloss": log_loss(val_played, p_val[p_iter])}


def table(val: pd.DataFrame, preds: dict[str, pd.Series], models) -> pd.DataFrame:
    rep = report(val, {m: preds[m] for m in models})
    rep["mse"] = rep["rmse"] ** 2
    return rep[["group", "model", "n", "rmse", "mse", "poisson_dev", "bias"]]


def judge(val: pd.DataFrame, base: dict, plus1: dict) -> dict:
    """The rule from tasks/016, as written. Nothing here is tuned."""
    y = val["points"]
    diff, lo, hi = bootstrap_mse_diff(val["opta_code"], y, plus1["preds"]["trees_v2"],
                                      base["preds"]["trees_v2"])
    line1 = bool(diff < 0 and hi < 0)
    mse = {(v, m): float(np.mean((r["preds"][m] - y) ** 2))
           for v, r in (("base", base), ("plus1", plus1)) for m in JUDGED}
    line2 = round(mse["plus1", "two_part_v2"], 3) <= round(mse["base", "two_part_v2"], 3)
    biases, line3 = {}, True
    for pos in POSITIONS:
        m = val["position"] == pos
        b = {v: float((r["preds"]["trees_v2"][m] - y[m]).mean())
             for v, r in (("base", base), ("plus1", plus1))}
        ok = abs(b["plus1"]) <= BIAS_LIMIT or (abs(b["base"]) > BIAS_LIMIT
                                              and abs(b["plus1"]) <= abs(b["base"]))
        biases[pos] = (b["base"], b["plus1"], ok)
        line3 &= ok
    return {"diff": (diff, lo, hi), "line1": line1, "mse": mse, "line2": line2,
            "biases": biases, "line3": line3, "passed": line1 and line2 and line3}


def veto(conn, base: dict, plus1: dict) -> None:
    """Score base and plus1 ONCE on 2026-27, each with 2025-26 added to its training seasons
    and the sizes and k chosen on validation. plus1 is dropped if its trees_v2 MSE is higher
    with the whole 95% interval above 0."""
    seasons = tuple(sorted(set(base["seasons"]) | set(plus1["seasons"]) | {VALIDATE, TEST}))
    df = train.load(conn, seasons=seasons)
    known = df[df["points"].notna()]
    test = known[known["season"] == TEST]
    out = {}
    for label, r in (("base", base), ("plus1", plus1)):
        want = tuple(r["seasons"]) + (VALIDATE,)
        tv = known[known["season"].isin(want)]
        check_seasons(tv, want, TEST)
        p_test = train.predict_played(train.fit_played(tv, r["p_iter"]), test)
        out[label] = train.predict_v2(tv, test, p_test, r["chosen_v2"])["trees_v2"]
    y = test["points"]
    diff, lo, hi = bootstrap_mse_diff(test["opta_code"], y, out["plus1"], out["base"])
    print(f"\nVETO, test season {TEST} (n={len(test)}, players={test['opta_code'].nunique()}), "
          f"trees_v2 trained on seasons + {VALIDATE}")
    for label in ("base", "plus1"):
        print(f"  {label}: MSE {np.mean((out[label] - y) ** 2):.4f}")
    print(f"  plus1 - base: {diff:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}]")
    dropped = diff > 0 and lo > 0
    print("  VETOED: plus1 is worse with the whole interval above 0; nothing ships." if dropped
          else "  NOT vetoed (weak test: 2026-27 has under a third of 2025-26's rows, so this "
               "is not evidence that the extra season helps).")


def main() -> None:
    pd.set_option("display.width", 200)
    conn = db.connect(readonly=True)
    # Only up to the validation season: the test season is not loaded unless plus1 passes.
    seasons = tuple(sorted({s for v in VARIANTS.values() for s in v} | {VALIDATE}))
    df = train.load(conn, seasons=seasons)
    assert set(df["season"]) == set(seasons), sorted(set(df["season"]))
    known = df[df["points"].notna()]
    check_dc_separate(known)
    val = known[known["season"] == VALIDATE]
    results = {label: tune(known, s, val) for label, s in VARIANTS.items()}
    print(f"Validation ({VALIDATE}): n={len(val)}, players={val['opta_code'].nunique()}")
    for label, r in results.items():
        print(f"\n=== {label}: trained on {', '.join(r['seasons'])} "
              f"(n train={int(known['season'].isin(r['seasons']).sum())}) ===")
        print(table(val, r["preds"], SHOWN).round(4).to_string(index=False))
        print(f"\nchosen trees_v1: {r['chosen']}; two_part_v1: {r['chosen_s']}; P iters: {r['p_iter']}")
        print(f"log loss of P (validation, all rows): {r['p_logloss']:.4f}")
        for v, c in r["chosen_v2"].items():
            print(f"chosen {v}: {c['params']}, k={c['k']}")
        print("v2 validation RMSE per setting:")
        print(r["grid"].pivot_table(index=["model", "loss", "max_iter"], columns="k",
                                    values="rmse").round(4).to_string())
    j = judge(val, results["base"], results["plus1"])
    d, lo, hi = j["diff"]
    print("\nTHE RULE (fixed in tasks/016 before any result)")
    print(f"1. trees_v2 MSE: base {j['mse']['base', 'trees_v2']:.4f}, plus1 "
          f"{j['mse']['plus1', 'trees_v2']:.4f}; plus1 - base {d:+.4f}, 95% interval "
          f"[{lo:+.4f}, {hi:+.4f}] (1000 draws, resampling players, seed 0): "
          f"{'PASS' if j['line1'] else 'FAIL'}")
    print(f"2. two_part_v2 MSE: base {j['mse']['base', 'two_part_v2']:.4f}, plus1 "
          f"{j['mse']['plus1', 'two_part_v2']:.4f} (compared to 3 decimals): "
          f"{'PASS' if j['line2'] else 'FAIL'}")
    print("3. trees_v2 bias per position (base, plus1), limit +-0.05:")
    for pos, (b, p, ok) in j["biases"].items():
        print(f"     {pos}: base {b:+.4f}, plus1 {p:+.4f}  {'ok' if ok else 'OUTSIDE'}")
    print(f"   {'PASS' if j['line3'] else 'FAIL'}")
    print(f"\nplus1 {'PASSES' if j['passed'] else 'FAILS'} validation.")
    if j["passed"]:
        veto(conn, results["base"], results["plus1"])
    else:
        print("The test season was not loaded or scored.")


if __name__ == "__main__":
    main()
