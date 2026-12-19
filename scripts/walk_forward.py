"""Walk-forward evaluation (task 017): run it, print the report. Read-only on the database.

    uv run python scripts/walk_forward.py --frozen-check   # only the GW2 fits + the check against train
    uv run python scripts/walk_forward.py                  # the full run (51 fits), then the report
    uv run python scripts/walk_forward.py --report-only    # print again from data/walk_forward/, no fitting
    uv run python scripts/walk_forward.py --force          # refit everything, ignore the cache

Predictions are saved per season and fit deadline in data/walk_forward/; a rerun reuses a file only
if its hash (settings, feature columns, training and predicted rows, source of walk_forward.py and
train.py) matches. Settings are what `train.run` chooses (write=False), once.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from real_fpl import db
from real_fpl.model import train, walk_forward as wf

OUT = Path("data/walk_forward")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 500)


def frozen_check(settings_result, frames_by_season: dict[str, dict]) -> bool:
    """trees_v1 and trees_v3 frozen == train's own report: n exactly, the rest to 4 decimals."""
    ok = True
    for season, report in (("2025-26", settings_result.validation), ("2026-27", settings_result.test)):
        tr = report[report.group == "all"].set_index("model")
        mine = wf.score_table({"frozen": frames_by_season[season]["frozen"]}, season)
        mine = mine[mine.group == "all"].set_index("model")
        for model in ("trees_v1", "trees_v3"):
            a, b = tr.loc[model], mine.loc[model]
            n_ok = int(a["n"]) == int(b["n"])
            if season == "2026-27" and not n_ok:
                # train's test report covers more rows once GW16 on is loaded: not comparable
                print(f"  frozen check {season} {model}: SKIPPED (train n={int(a['n'])}, mine n={int(b['n'])})")
                continue
            cells = {k: abs(float(a[k]) - float(b[k])) for k in ("rmse", "poisson_dev", "bias")}
            good = n_ok and all(round(float(a[k]), 4) == round(float(b[k]), 4) for k in cells)
            ok &= good
            print(f"  frozen check {season} {model}: n train={int(a['n'])} mine={int(b['n'])}; "
                  + "; ".join(f"{k} {float(a[k]):.6f} vs {float(b[k]):.6f}" for k in cells)
                  + f"  -> {'OK' if good else 'MISMATCH'}")
    return ok


def build_tasks(df, settings, threads, force, only_first=False):
    """Every fit of every season: (key, train rows, predicted rows, settings, threads), skipping
    the ones whose cache file matches. Also runs the guards of check_fit_rows on every fit."""
    tasks, cached = [], {}
    for season in wf.EARLIER:
        for s in wf.deadlines(df, season):
            if only_first and s != wf.FIRST_DEADLINE:
                continue
            tr = wf.training_rows(df, season, s)
            wf.check_fit_rows(tr, df, season, s)
            rows = wf.prediction_rows(df, season, s)
            digest = wf.fit_hash(settings, tr, rows)
            path = wf.cache_path(OUT, season, s)
            hit = None if force else wf.load_cached(path, digest)
            if hit is not None:
                cached[season, s] = hit
            else:
                tasks.append(((season, s, digest), tr, rows, settings, threads))
    return tasks, cached


def run_tasks(tasks, procs, cached, settings):
    if not tasks:
        return
    with ProcessPoolExecutor(max_workers=min(procs, len(tasks))) as pool:
        for (season, s, digest), preds, secs in pool.map(wf.run_fit, tasks):
            wf.save_cached(wf.cache_path(OUT, season, s), digest, settings, preds)
            cached[season, s] = preds
            print(f"  fitted {season} GW{s:02d} in {secs:.0f}s", flush=True)


def report(df, preds_by_season):
    frames_by_season = {}
    for season, preds in preds_by_season.items():
        frames_by_season[season] = {
            sched: wf.attach_truth(wf.assemble(preds, sched), df) for sched in wf.SCHEDULES}
    for season, frames in frames_by_season.items():
        print(f"\n{'=' * 100}\nSEASON {season}\n{'=' * 100}")
        print("\n-- 1. scores per schedule (n, rmse, mse, poisson_dev, bias)")
        t = wf.score_table(frames, season)
        for model in wf.MODELS:
            print(f"\n{model}")
            print(t[t.model == model].drop(columns=["season", "model"]).to_string(index=False, float_format="%.4f"))
        print("\n-- 2. QUESTION 1: MSE difference (new - base), 95% intervals by player and by gameweek")
        q1 = wf.question1(frames)
        for _, r in q1.iterrows():
            print(f"{r.model:17s} {r.comparison:18s} {r['diff']:+.4f}  by player [{r['by player'][0]:+.4f}, "
                  f"{r['by player'][1]:+.4f}]  by gameweek [{r['by gameweek'][0]:+.4f}, {r['by gameweek'][1]:+.4f}]  "
                  f"-> {r.verdict}")
        for model in wf.MODELS:
            print(f"\n-- 3. curve {model}: per deadline (weekly better in "
                  f"{(wf.curve(frames, model)['diff'] < 0).sum()} of {len(wf.curve(frames, model))})")
            print(wf.curve(frames, model).to_string(index=False, float_format="%.4f"))
            print(wf.phase_table(frames, season, model).to_string(index=False, float_format="%.4f"))
        if season == "2025-26":
            print("\n-- 4. DC: trees_v1 bias for DEF on 2025-26, frozen vs weekly")
            sub = {k: v[v["position"] == "DEF"] for k, v in frames.items()}
            print("all DEF:", {k: round(float(v["trees_v1"].mean() - v["points"].mean()), 4) for k, v in sub.items()})
            print(wf.phase_table(sub, season, "trees_v1", stat="bias").to_string(index=False, float_format="%.4f"))
        print("\n-- 5. QUESTION 2: trees_v3 - trees_v3_without (MSE)")
        q2 = wf.question2(frames)
        for sched in ("frozen", "weekly"):
            iv = q2[sched]
            print(f"{sched:7s} {iv['diff']:+.4f}  by player [{iv['player'][0]:+.4f}, {iv['player'][1]:+.4f}] "
                  f"(width {iv['player'][1] - iv['player'][0]:.4f})  by gameweek [{iv['by_gw'][0]:+.4f}, "
                  f"{iv['by_gw'][1]:+.4f}] (width {iv['by_gw'][1] - iv['by_gw'][0]:.4f})  -> {iv['verdict']}")
        print(f"change (weekly's difference minus frozen's): {q2['change']:+.4f}; verdicts agree: {q2['agree']}")
    return frames_by_season


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--frozen-check", action="store_true", help="only the GW2 fits and the check")
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    # Processes x threads must stay within the cores (checked by the caller, see the spec).
    os.environ["OMP_NUM_THREADS"] = str(a.threads)

    conn = db.connect(readonly=True)
    df = wf.restrict(train.load(conn))
    print({s: len(g) for s, g in df.groupby("season", observed=True)}, "rows (known, 2026-27 through GW15)")

    settings_file = OUT / "settings.json"
    result = None
    if a.report_only:
        settings = json.loads(settings_file.read_text())
    else:
        # The same code `train` runs to choose its settings. Its test report scores every known
        # 2026-27 row: only used for the frozen check, and never printed in full.
        result = train.run(conn, write=False)
        settings = wf.settings_from(result.chosen, result.chosen_v3, result.p_v3["validation"]["p_iter"])
        OUT.mkdir(parents=True, exist_ok=True)
        settings_file.write_text(json.dumps(settings, indent=1))
    print("settings:", settings)

    preds: dict[str, dict[int, pd.DataFrame]] = {s: {} for s in wf.EARLIER}
    if not a.report_only:
        # 1. the GW2 fits (frozen) of both seasons, checked against train before anything else
        tasks, cached = build_tasks(df, settings, a.threads, a.force, only_first=True)
        run_tasks(tasks, 2, cached, settings)
        first = {s: {2: cached[s, 2]} for s in wf.EARLIER}
        # frozen over ALL deadlines: the GW2 fit predicts every deadline's rows
        fr = {s: {"frozen": wf.attach_truth(wf.assemble(first[s], "frozen"), df)} for s in wf.EARLIER}
        ok = frozen_check(result, fr)
        if not ok:
            print("FROZEN CHECK FAILED: stopping before the full run")
            return 1
        print("frozen check passed")
        if a.frozen_check:
            return 0
        # 2. time, estimate, then the rest
        tasks, cached = build_tasks(df, settings, a.threads, a.force)
        # build_tasks recomputes hashes; the GW2 files just written are cache hits now
        if tasks:
            rows_total = sum(len(t[1]) for t in tasks)
            import time
            probe = tasks[0]
            t0 = time.perf_counter()
            key, p0, secs = wf.run_fit(probe)
            wf.save_cached(wf.cache_path(OUT, key[0], key[1]), key[2], settings, p0)
            cached[key[0], key[1]] = p0
            per_row = secs / len(probe[1])
            est = per_row * (rows_total - len(probe[1])) / min(a.procs, max(1, len(tasks) - 1))
            print(f"timed {key[0]} GW{key[1]}: {secs:.0f}s on {a.threads} threads "
                  f"({len(probe[1])} rows). Expected for the other {len(tasks) - 1} fits on "
                  f"{a.procs} processes: about {est / 60:.0f} min", flush=True)
            run_tasks(tasks[1:], a.procs, cached, settings)
        for (season, s), p in cached.items():
            preds[season][s] = p
    else:
        for season in wf.EARLIER:
            for s in wf.deadlines(df, season):
                path = wf.cache_path(OUT, season, s)
                preds[season][s] = pickle_load(path)
    for season in preds:
        assert sorted(preds[season]) == wf.deadlines(df, season), f"missing fits for {season}"
    report(df, preds)
    return 0


def pickle_load(path):
    import pickle
    return pickle.loads(path.read_bytes())["preds"]


if __name__ == "__main__":
    sys.exit(main())
