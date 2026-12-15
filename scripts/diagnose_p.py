"""Task 003a, items 4-6: why is P(plays) what it is, and what could fixing it buy?

Run:  uv run python scripts/diagnose_p.py

This only READS the database (a read-only connection) and writes nothing, in the
database or anywhere else. It is the evidence behind docs/modelling.md, kept in the repo so
the numbers can be reproduced. Items 1-3 (fine bins, regulars, horizons) are printed by
`real-fpl train` itself; this adds the pieces that are too heavy or too one-off for that
report, plus the flag-free cut of regulars.

It reuses train.py's fit/predict functions and the SPLIT, so it measures the model that is
actually used. Sizes are the ones train.py would choose (picked on the validation season the
same way); nothing is tuned here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from real_fpl import db
from real_fpl.config import load_config
from real_fpl.model import availability, train
from real_fpl.model.evaluate import (FINE_EDGES, SPLIT, calibration_bins, log_loss,
                                     metrics, regular)

# The three evidence players from the spec (Erik's squad, live GW15).
LIVE_PLAYERS = {"Vuskovic": "p610799", "Calafiori": "p466075", "Haaland": "p223094"}


def show(title: str, t: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(t.round(3).to_string(index=False))


def played(df: pd.DataFrame) -> pd.Series:
    return (df["actual_minutes"] > 0).astype(int)


def summary_row(name: str, y: pd.Series, p: pd.Series) -> dict:
    """Bias (mean P - actual share) is one question; separation (AUC) is another."""
    auc = roc_auc_score(y, p) if y.nunique() > 1 else float("nan")
    return {"group": name, "n": len(y), "mean_P": p.mean(), "actual": y.mean(),
            "bias": p.mean() - y.mean(), "log_loss": log_loss(y, p), "auc": auc}


def main() -> None:
    # readonly=True: the server itself refuses writes, so this script cannot change data.
    conn = db.connect(readonly=True)
    df = train.load(conn)
    known = df[df["points"].notna()]
    trn = known[known.season.isin(SPLIT["train"])]
    val = known[known.season.isin(SPLIT["validate"])]
    test = known[known.season.isin(SPLIT["test"])]
    tv = pd.concat([trn, val])

    # ---- sizes, chosen the way train.run chooses them (validation) --------------------
    p_models = {n: train.fit_played(trn, n) for n in train.P_ITERS}
    p_val_all = {n: train.predict_played(m, val) for n, m in p_models.items()}
    p_iter = min(train.P_ITERS, key=lambda n: log_loss(played(val), p_val_all[n]))
    clf_val = p_models[p_iter]
    p_val = p_val_all[p_iter]
    # S size: the grid entry whose product with this P has the lowest validation RMSE.
    s_scores = {}
    for params in train.GRID:
        tp = train.two_part(p_val, train.fit_if_played(trn, params), val)
        s_scores[train.two_part_name(params)] = (metrics(val["points"], tp)["rmse"], params)
    chosen_s = min(s_scores.values(), key=lambda t: t[0])[1]
    print(f"P classifier size (validation log loss): max_iter={p_iter}; S: {chosen_s}")

    # ---- summaries: bias and separation, kept apart --------------------------------
    p_test_clf = train.fit_played(tv, p_iter)
    p_test = train.predict_played(p_test_clf, test)
    rows = []
    for split, d, p in (("validation", val, p_val), ("test", test, p_test)):
        for gname, mask in (("all", pd.Series(True, index=d.index)),
                            ("regulars", regular(d)),
                            ("strict regulars", regular(d, strict=True)),
                            ("regulars, not strict", regular(d) & ~regular(d, strict=True))):
            rows.append({"split": split, **summary_row(gname, played(d)[mask], p[mask])})
    show("Summary: bias (mean P - actual) and separation (AUC within the group)",
         pd.DataFrame(rows))

    # ---- flag-free regulars (test season, decision gameweeks with a snapshot) -------
    ch = availability.chances(conn)
    snap_gws = sorted(ch[ch.season.isin(SPLIT["test"])].decision_gw.unique())
    # Where a snapshot exists, a null chance means "FPL has no concern" (fit). Where none
    # exists it means "unknown", so those decision gameweeks are left out of this cut.
    # Printed from the rows, not from snap_gws: snapshots also exist for the live deadline and
    # the one after it, which have no known outcomes and so add nothing here.
    has_snap = test["decision_gw"].isin(snap_gws)
    used = test[has_snap].groupby("decision_gw")["horizon"].unique().map(lambda h: sorted(h.tolist()))
    print(f"\nTest decision gameweeks used (snapshot + known outcome), with horizons: {used.to_dict()}")
    no_flag = test["chance_next"].isna() | (test["chance_next"] == 100)
    reg = regular(test)
    cut = reg & has_snap
    rows = [summary_row("regulars, snapshot GWs", played(test)[cut], p_test[cut]),
            summary_row("  ... with no flag", played(test)[cut & no_flag], p_test[cut & no_flag]),
            summary_row("  ... flagged (<100)", played(test)[cut & ~no_flag], p_test[cut & ~no_flag])]
    show("Regulars on snapshot gameweeks, by FPL flag", pd.DataFrame(rows))
    m = cut & no_flag
    show("Fine bins, regulars with no flag (test, snapshot GWs)",
         calibration_bins(played(test)[m], p_test[m]))

    # ---- item 4a: permutation importance ----------------------------------------
    # Shuffle one feature at a time on the validation rows and see how much log loss gets
    # worse: a big rise means the classifier leans on that feature. Fitted on train,
    # scored on validation, as the spec says.
    cols = list(clf_val.feature_names_in_)
    pi = permutation_importance(clf_val, val[cols], played(val), scoring="neg_log_loss",
                                n_repeats=5, random_state=0, n_jobs=1)
    imp = (pd.DataFrame({"feature": cols, "log_loss_increase": pi.importances_mean,
                         "std": pi.importances_std})
           .sort_values("log_loss_increase", ascending=False))
    show("Item 4a: permutation importance of the P classifier (validation, log loss)", imp.head(15))

    # ---- item 4b: the live rows of three players next to the median regular --------
    season = load_config()["current_season"]
    cur = df[df.season == season]
    live = cur[cur.decision_gw == cur.decision_gw.max()]
    clf_live = train.fit_played(known, p_iter)
    p_live = train.predict_played(clf_live, live)
    live_h0 = live[live.horizon == 0]
    med = live_h0[regular(live_h0)][cols].median(numeric_only=True)
    out = {"median regular (h=0)": med}
    for who, code in LIVE_PLAYERS.items():
        r = live_h0[live_h0.opta_code == code]
        if r.empty:
            print(f"(no live h=0 row for {who} {code})")
            continue
        out[who] = r.iloc[0][cols]
    tab = pd.DataFrame(out)
    tab.loc["P (live classifier)"] = np.nan
    for who, code in LIVE_PLAYERS.items():
        r = live_h0[live_h0.opta_code == code]
        if not r.empty:
            tab.loc["P (live classifier)", who] = p_live[r.index[0]]
    tab.loc["P (live classifier)", "median regular (h=0)"] = p_live[live_h0[regular(live_h0)].index].median()
    print("\nItem 4b: live features (decision GW "
          f"{int(live.decision_gw.max())}, horizon 0), P last row")
    print(tab.drop(index=["position"], errors="ignore").to_string(float_format=lambda v: f"{v:.3f}"))

    # ---- item 5: what the 0-minute label is made of ------------------------------
    # The data cannot say "on the bench, unused" vs "not in the squad": both are a
    # player_gw row with 0 minutes. So split by what the PAST says about him instead.
    def past_group(d: pd.DataFrame) -> pd.Series:
        g = pd.Series("in between", index=d.index)
        g[regular(d)] = "regular"
        g[d["minutes_l4"] == 0] = "played, but not in last 4"
        g[d["n_apps"] == 0] = "never played this season"
        g[d["minutes_l4"].isna() & (d["n_apps"] != 0)] = "no history"
        return g

    for split, d in (("train 2024-25", trn), ("validation 2025-26", val)):
        pg = past_group(d)
        t = (pd.DataFrame({"g": pg, "zero": (d["actual_minutes"] == 0)})
             .groupby("g").agg(n=("zero", "size"), share_zero_minutes=("zero", "mean")))
        t["share_of_all_zero_rows"] = t["n"] * t["share_zero_minutes"] / (t["n"] * t["share_zero_minutes"]).sum()
        show(f"Item 5a: rows with 0 minutes, by past ({split})", t.reset_index())

    # Does the pile of fringe/absent rows drag regulars' P down? Fit the same classifier
    # on rows with minutes_l4 > 0 only and compare on validation regulars. A diagnostic
    # inside this script, not a change to the model: that model is untouched.
    sub = trn[trn["minutes_l4"] > 0]
    clf_sub = train.fit_played(sub, p_iter)
    p_sub = train.predict_played(clf_sub, val)
    rows = []
    for gname, mask in (("val regulars", regular(val)),
                        ("val strict regulars", regular(val, strict=True)),
                        ("val minutes_l4 > 0", val["minutes_l4"] > 0)):
        rows.append({**summary_row(f"{gname}: all-rows fit", played(val)[mask], p_val[mask]),
                     "fit": "all training rows"})
        rows.append({**summary_row(f"{gname}: minutes_l4>0 fit", played(val)[mask], p_sub[mask]),
                     "fit": "minutes_l4 > 0 rows only"})
    print(f"\nItem 5b: refit on {len(sub):,} of {len(trn):,} training rows (minutes_l4 > 0)")
    print(pd.DataFrame(rows).drop(columns="fit").round(4).to_string(index=False))
    print("Limit: a bench player and an unlisted one are both 0 minutes, so the 'dragging' "
          "test is by past minutes, not by squad status.")

    # ---- item 6: what it costs (test season) -----------------------------------
    s_test = train.fit_if_played(tv, chosen_s)
    s_pred = train.predict(s_test, test)
    # Replace P by the actual rate of its fine bin. The rates come from the TEST outcomes
    # themselves, so this is an optimistic bound on *recalibrating* P (a perfect bin-wise
    # fix), and says nothing about what better features could buy.
    y = played(test)
    edges = list(FINE_EDGES)
    bin_id = pd.cut(p_test, bins=edges, right=False, include_lowest=True)
    bin_id = bin_id.fillna(bin_id.cat.categories[-1])  # P == 1.0 belongs in the last bin
    rate = y.groupby(bin_id, observed=True).transform("mean")
    # Only rows with P >= 0.5 are replaced: the 0-0.50 bin is far too coarse (P of 0.01 and
    # 0.45 would both become 0.12), and that loss of resolution would swamp what we measure.
    rate = rate.where(p_test >= 0.5, p_test)
    variants = {"two_part_v1 (P as fitted)": p_test * s_pred,
                "P>=0.5 -> its bin's actual rate": rate * s_pred}
    rows = []
    for gname, mask in (("all", pd.Series(True, index=test.index)),
                        ("regulars", regular(test)),
                        ("strict regulars", regular(test, strict=True))):
        for vname, pred in variants.items():
            mm = metrics(test.loc[mask, "points"], pred[mask])
            rows.append({"group": gname, "prediction": vname, "n": mm["n"],
                         "poisson_dev": mm["poisson_dev"], "rmse": mm["rmse"],
                         "mse": mm["rmse"] ** 2, "bias": mm["bias"]})
    show("Item 6: cost on the test season (optimistic bound for the bin-rate row)",
         pd.DataFrame(rows))


if __name__ == "__main__":
    main()
