"""Command line interface."""

from __future__ import annotations

import logging

import typer
from rich.console import Console
from rich.table import Table

from . import db
from .sources import fpl as fpl_source
from .sources import pl_official

app = typer.Typer(add_completion=False, help="Premier League / FPL data ingestion.")
console = Console()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@app.command("init-db")
def init_db() -> None:
    """Create the schema."""
    conn = db.connect()
    db.init_db(conn)
    console.print("[green]schema ready[/green]")


@app.command("fetch-fpl")
def fetch_fpl(
    snapshot: bool = typer.Option(False, "--snapshot", help="Bootstrap + fixtures (two requests)."),
    all_: bool = typer.Option(False, "--all", help="Bootstrap + fixtures + every player."),
) -> None:
    """Fetch from the FPL API."""
    if not (snapshot or all_):
        raise typer.BadParameter("pass --snapshot or --all")

    conn = db.connect()
    db.init_db(conn)

    bootstrap, fetched_at = fpl_source.fetch_bootstrap(conn)
    result = fpl_source.ingest_snapshot(conn, bootstrap, fetched_at)
    console.print(
        f"[green]snapshot[/green] gw={result['gameweek']} at {result['snapshot_ts']}: "
        f"{result['players']} players, {result['snapshots']} snapshot rows"
    )

    # The tracked team, when this machine has REAL_FPL_ENTRY_ID set (the server
    # does; laptops don't). Its own failure must not cost the snapshot, which is
    # already stored and is the part that can never be re-fetched.
    from .config import entry_id

    eid = entry_id()
    if eid is not None:
        try:
            r = fpl_source.ingest_entry(conn, eid)
            console.print(f"[green]entry[/green] {r['gameweeks']} gameweeks, picks for "
                          f"{r['picks_fetched_for'] or 'nothing new'}, {r['auto_subs']} auto subs, "
                          f"{r['transfers']} transfers")
        except Exception as exc:  # noqa: BLE001
            # After a database error the transaction is dead until a rollback; without this
            # the --all steps below would all fail with "current transaction is aborted".
            conn.rollback()
            console.print(f"[yellow]entry fetch failed:[/yellow] {exc}")

    # Fixtures in every run, so a match is marked finished within hours, not at 04:00 the
    # next day. Like the entry fetch, its failure must not stop what follows (the snapshot
    # is already stored; --all's histories still have work to do).
    try:
        n = fpl_source.ingest_fixtures(conn)
        console.print(f"[green]fixtures[/green] {n} rows")
    except Exception as exc:  # noqa: BLE001
        conn.rollback()
        console.print(f"[yellow]fixtures fetch failed:[/yellow] {exc}")

    if all_:

        with console.status("fetching player histories...") as status:
            def progress(i: int, total: int, name: str) -> None:
                status.update(f"player histories {i}/{total} — {name}")

            hist = fpl_source.ingest_player_histories(conn, bootstrap, progress)

        console.print(
            f"[green]histories[/green] {hist['players_fetched']} players, "
            f"{hist['player_gw_rows']} match rows, "
            f"{hist['player_season_rows']} past-season rows"
        )
        if hist["failures"]:
            console.print(f"[yellow]{len(hist['failures'])} players failed[/yellow]")

        # Last, so it can never cost the FPL data above (all of it is already stored). It runs
        # even if the FPL fixtures step failed: this is a different API, so one being down says
        # nothing about the other.
        _fetch_cups(conn, [], warn_only=True)


def _fetch_cups(conn, seasons: list[str], warn_only: bool = False) -> None:
    """Run the cup step and print what it did. With warn_only, nothing it does can raise."""
    try:
        r = pl_official.ingest_cups(conn, seasons or None, player_list=bool(seasons))
    except Exception as exc:  # noqa: BLE001
        if not warn_only:
            raise
        conn.rollback()  # a database error leaves the transaction dead until a rollback
        console.print(f"[yellow]cup matches fetch failed:[/yellow] {exc}")
        return
    console.print(f"[green]cups[/green] {r['fixtures']} matches listed, {r['matches']} line-ups stored, "
                  f"{r['births']} birth dates filled")
    if r["skipped"]:
        console.print(f"[yellow]{r['skipped']} matches skipped (tried again next run)[/yellow]")
    for problem in r["problems"]:
        console.print(f"cups: {problem}", style="yellow", markup=False)


@app.command("fetch-cups")
def fetch_cups(
    season: list[str] = typer.Option(
        None, "--season",
        help="Season like 2024-25; repeatable. Backfills it, with the player list for birth dates. "
             "Default: the current season only.",
    ),
) -> None:
    """Fetch European and cup matches and who played (SERVER ONLY)."""
    conn = db.connect()
    db.init_db(conn)
    _fetch_cups(conn, list(season or []))


@app.command("fetch-historical")
def fetch_historical(
    season: list[str] = typer.Option(
        None, "--season", help="Season like 2024-25; repeatable. Default: all in config."
    ),
) -> None:
    """Backfill closed seasons from the historical mirror (one-off per season)."""
    from .config import load_config
    from .sources import historical

    conn = db.connect()
    db.init_db(conn)
    seasons = season or load_config()["historical"]["seasons"]
    for s in seasons:
        with console.status(f"backfilling {s}..."):
            r = historical.ingest_season(conn, s)
        console.print(
            f"[green]{s}[/green] player_gw {r['player_gw']:,}, fixtures {r['fixtures']}, "
            f"teams {r['teams']}, season_players {r['season_players']}, "
            f"new players {r['new_players']}"
            + (f", [yellow]{r['unmapped_rows']} unmapped rows[/yellow]" if r["unmapped_rows"] else "")
        )


@app.command("build-features")
def build_features() -> None:
    """Rebuild the derived Phase 2 tables from the facts."""
    from .features.model_rows import build_all

    conn = db.connect()
    db.init_db(conn)
    for table, n in build_all(conn).items():
        console.print(f"[green]{table}[/green] {n:,} rows")


@app.command("train")
def train_cmd(
    no_write: bool = typer.Option(False, "--no-write", help="Evaluate only; don't write predictions."),
) -> None:
    """Compare baselines and trees, then write live predictions."""
    import pandas as pd

    from .model.train import run

    conn = db.connect()
    db.init_db(conn)
    r = run(conn, write=not no_write)
    pd.set_option("display.width", 160)
    cols = ["group", "model", "n", "rmse", "poisson_dev", "corr", "bias", "mae"]
    console.print("[bold]Validation (2025-26), models trained on 2024-25[/bold]")
    # Plain print: rich would read "trees[poisson, 200]" as markup and drop it.
    print(r.validation[cols].round(3).to_string(index=False))
    print(f"\nchosen: {r.chosen}")
    print("\nv3 (points without DC points + expected DC points, with minutes_last), "
          "validation RMSE per setting:")
    print(r.v3_grid.pivot_table(index=["model", "loss", "max_iter"], columns="k", values="rmse")
          .round(4).to_string())
    for version, c in r.chosen_v3.items():
        print(f"chosen {version}: {c['params']}, k={c['k']}")
    console.print("\n[bold]Test (2026-27 so far), trained on 2024-25 + 2025-26[/bold]")
    print(r.test[cols].round(3).to_string(index=False))
    for split, c in (r.calibration or {}).items():
        print(f"\nP(plays) calibration of v1's P (no minutes_last), {split}: log loss {c['log_loss']:.4f}")
        print(c["table"].round(3).to_string(index=False))
        # Task 003a: the same check zoomed in on regulars. n counts rows, and one
        # player's match appears up to 3 times, so read gaps of a point or so as noise.
        for title, t in c["detail"].items():
            print(f"\n  P(plays), {split}: {title}")
            print(t.round(3).to_string(index=False))
    for split, c in (r.p_v3 or {}).items():
        print(f"\nP(plays) of v3 (with minutes_last), {split}: log loss {c['log_loss']:.4f}, "
              f"{c['p_iter']} iterations")
    for version, n in r.written.items():
        console.print(f"[green]predictions[/green] {version}: {n:,} rows")


@app.command("ask-llm")
def ask_llm(
    prompt: str = typer.Argument("", help="What to ask Gemini (ignored with --json)."),
    as_json: bool = typer.Option(False, "--json", help="Pick one of our top 5 predicted players, as checked JSON."),
) -> None:
    """Send a prompt to Gemini and print the reply and token counts."""
    import json

    from . import llm
    from .transform import llm as t

    def fail(msg: str) -> None:
        # markup=False: error text may contain [brackets] that rich would eat.
        console.print(msg, style="red", markup=False, soft_wrap=True)
        raise typer.Exit(1)

    shortlist = None
    if as_json:
        shortlist = llm.top_predictions()
        if not shortlist:
            console.print("no predictions yet")
            raise typer.Exit(0)
        prompt = (
            "You are helping with Fantasy Premier League. Here are the top 5 players by "
            "predicted points for the next gameweek (JSON):\n"
            + json.dumps(shortlist)
            + "\nPick the one to buy. Give his opta_code as `pick` and a short `reason`."
        )
    elif not prompt:
        fail("give a prompt, e.g. real-fpl ask-llm \"What is FPL?\"")

    try:
        reply = llm.generate(prompt, t.PICK_SCHEMA if as_json else None)
        text = t.extract_text(reply)
    except (llm.LLMError, t.BadReply) as exc:
        fail(str(exc))
    usage = t.extract_usage(reply)

    if as_json:
        try:
            pick = t.validate_pick(text, {r["opta_code"] for r in shortlist})
        except t.BadReply as exc:
            print(text)
            fail(f"rejected: {exc}")
        who = next(r for r in shortlist if r["opta_code"] == pick["pick"])
        print(f"pick:   {who['name']} ({who['team']}, {who['position']}) {pick['pick']}")
        print(f"reason: {pick['reason']}")
    else:
        print(text)
    print(
        f"tokens: prompt {usage['promptTokenCount']}, reply {usage['candidatesTokenCount']}, "
        f"total {usage['totalTokenCount']}"
    )


def _fmt(v, spec: str) -> str:
    return "-" if v is None else spec.format(v)


def _outlook(v) -> str:
    """The fixture outlook, or an en dash when a fixture in its range has no rating."""
    return "–" if v is None else f"{v:.2f}"


def _rest_note(f: dict) -> str:
    return " [may be rested]" if f["may_be_rested"] else ""


def _sp(p: dict) -> str:
    """' SP P1* C2' after the club (a * = changed in the window); nothing without a role."""
    return f" SP {p['set_pieces']}" if p.get("set_pieces") else ""


def _rest_facts(f: dict) -> str:
    cup = f["cup_after"]
    return (f"age {_fmt(f['age'], '{}')}, {_fmt(f['minutes_7d'], '{}')} mins in 7 days, cup after: "
            + (f"{cup['competition']} {cup['opponent']} {cup['kickoff_utc'][:10]}" if cup else "none"))


@app.command("transfers")
def transfers_cmd(
    free: int = typer.Option(1, "--free", min=0, max=5, help="Free transfers you have this week (0-5)."),
    top: int = typer.Option(20, "--top", min=1, help="How many candidates to print."),
    wide: bool = typer.Option(False, "--wide", help="Also show season quality, age, recent minutes and cup matches."),
) -> None:
    """List the best single transfers for the tracked team, plus the roll row (read-only)."""
    from . import transfers as tr
    from .web import queries

    try:
        r = tr.load_and_search(free)
    except (tr.NoData, ValueError) as exc:
        console.print(str(exc), style="red", markup=False)
        raise typer.Exit(1)

    m = lambda x: f"{x / 10:.1f}"  # tenths -> millions, display only
    pts = lambda v: " ".join(f"{x:5.2f}" for x in v)
    console.print(
        f"model {r['model_version']}, decision GW {r['decision_gw']} "
        f"(squad from GW {r['pick_gw']} + {r['applied_transfers']} newer transfer(s)), free transfers {free}",
        markup=False)
    # Plain lines, not a rich Table: this many columns wrap badly in a narrow terminal.
    console.print("Current squad: points GW+0/1/2 | weeks in XI | P(plays) GW+0/1/2 | fixture outlook "
                  "for his position (GW+3..+7, higher = easier, – = unrated fixture) | price trend | owned %", markup=False)
    for p in r["squad"]:
        f = p["factors"]
        console.print(
            f"{p['position']} {p['name']} ({p['club'] or '?'}){_sp(p)}{_rest_note(f)} now {m(p['now'])} paid {m(p['paid'])} "
            f"sell {m(p['sell'])} | {pts(p['points'])} | XI {p['xi_weeks']}/3 | "
            f"P {'/'.join(f'{x:.2f}' for x in f['p'])} | outlook {_outlook(f['outlook'])} | "
            f"{f['trend']} | own {_fmt(f['owned'], '{:.1f}')}%" + ("  drop costs 0.1" if p["sell_drop_costs"] else "")
            + (f" | {_rest_facts(f)}" if wide else ""),
            markup=False, soft_wrap=True)
    console.print(f"bank {m(r['bank'])}  ({r['bank']} tenths)", markup=False)
    console.print(f"V(current) = {r['value']:.2f} (best XI + bench cover)  per GW: {pts(r['value_per_gw'])}",
                  markup=False)
    for g, (cv, ci) in enumerate(zip(r["cover_per_gw"], r["cover_info"])):
        console.print(f"  GW+{g}: bench cover {cv:.2f} ({ci['scenarios']} scenarios)", markup=False)
    if r["no_prediction"]:
        console.print(f"{r['no_prediction']} squad player(s) have no prediction (counted as 0)", markup=False)
    console.print(f"{len(r['no_p_plays'])} squad player(s) have no {queries.IF_PLAYS_VERSION} row (P = 1)"
                  + (": " + ", ".join(r["no_p_plays"]) if r["no_p_plays"] else ""), markup=False)
    console.print(f"computed in {r['elapsed']:.1f} s", markup=False)

    # Plain lines, not a rich Table: ten columns of names wrap badly in a narrow terminal.
    console.print(f"Top {top} of {len(r['candidates'])} candidates by net "
                  "(gain incl. bench cover, per GW+0/+1/+2)", markup=False)
    for c in r["candidates"][:top]:
        o, i = c["out"], c["in"]
        fi, fo = c["in_factors"], c["out_factors"]
        flags = ("  rise blocks move" if c["buy_rise_blocks"] else "") + ("  drop costs 0.1" if c["sell_drop_costs"] else "")
        line = (
            f"{o['name']} ({o['club']}){_sp(o)}{_rest_note(fo)} sell {m(c['sell_out'])} -> "
            f"{i['name']} ({i['club']}){_sp(i)}{_rest_note(fi)} "
            f"{m(c['price_in'])}  bank after {m(c['bank_after'])}  "
            f"gain {c['gain_gw'][0]:+.2f} {c['gain_gw'][1]:+.2f} {c['gain_gw'][2]:+.2f} = {c['gain']:+.2f} "
            f"(cover {c['gain'] - c['gain_xi']:+.2f})  hit {c['hit']}  net {c['net']:+.2f}  "
            f"| IN P {'/'.join(f'{x:.2f}' for x in fi['p'])} outlook {_outlook(fi['outlook'])} vs {_outlook(fo['outlook'])} "
            f"trend {fi['trend']} own {_fmt(fi['owned'], '{:.1f}')}% riser {_fmt(fi['riser'], '{:+.2f}')}{flags}")
        if wide:
            line += (f" | xGI/90 {_fmt(fi['xgi90'], '{:.2f}')} mins {_fmt(fi['minutes_share'], '{:.0%}')} "
                     f"pts/m {_fmt(fi['points_per_m'], '{:.1f}')} (OUT: trend {fo['trend']} "
                     f"own {_fmt(fo['owned'], '{:.1f}')}%)"
                     f" | IN {_rest_facts(fi)} | OUT {_rest_facts(fo)}")
        console.print(line, markup=False, soft_wrap=True)
    ro = r["roll"]
    console.print(
        f"ROLL: gain 0, hit 0, net 0, free transfers next week: {ro['free_next_week']}", markup=False)
    shown = [p["factors"] for p in r["squad"]]
    for c in r["candidates"][:top]:
        shown += [c["in_factors"], c["out_factors"]]
    if any(f["may_be_rested"] for f in shown):
        console.print("May be rested: weak evidence, worth about 0.3 points at most. "
                      "Use it only between moves that close.", markup=False, soft_wrap=True)


@app.command("free-hit")
def free_hit_cmd(
    gw: int = typer.Option(None, "--gw", help="Show both teams for this gameweek (default: the biggest gain)."),
) -> None:
    """Free hit teams (main + differential) per gameweek, compared with the current squad (read-only)."""
    from . import freehit as fh

    try:
        r = fh.load_and_solve(gw)
    except (fh.NoData, ValueError) as exc:
        console.print(str(exc), style="red", markup=False)
        raise typer.Exit(1)

    m = lambda x: f"{x / 10:.1f}"  # tenths -> millions, display only
    cap = r["differential"]
    console.print(
        f"model {r['model_version']}, decision GW {r['decision_gw']}, budget {m(r['budget'])}m "
        f"(squad selling value + bank); values = best XI + captain + bench cover", markup=False)
    console.print(
        f"differential: at most {cap['max_starters']} starters owned above {cap['owned_above']}%; "
        f"bench weights first sub {r['bench']['first_sub']}, other outfield "
        f"{r['bench']['other_outfield']}, keeper {r['bench']['gk']}", markup=False)
    console.print("GW | current | main (gain) | differential (gain) | diff costs | chip", markup=False)
    for x in r["gameweeks"]:
        def cell(t):
            return "none (no legal team)" if t is None else f"{t['value']:.2f} ({t['gain']:+.2f})"
        dc = "-" if x["diff_cost"] is None else f"{x['diff_cost']:.2f}"
        console.print(f"GW{x['gw']} | {x['current']:.2f} | {cell(x['main'])} | {cell(x['diff'])} | "
                      f"{dc} | {x['chip']}", markup=False)
    if r["show_gw"] is not None:
        x = next(g for g in r["gameweeks"] if g["gw"] == r["show_gw"])
        for name, title in (("main", "MAIN"), ("diff", "DIFFERENTIAL")):
            team = x[name]
            if team is None:
                console.print(f"GW{x['gw']} {title}: no legal team", markup=False)
                continue
            console.print(f"GW{x['gw']} {title}: value {team['value']:.2f}, gain {team['gain']:+.2f}", markup=False)
            for p in team["players"]:
                owned = "?" if p["owned"] is None else f"{p['owned']:.1f}"
                console.print(
                    f"  {'bench ' if p['bench'] else 'XI    '}{p['position']} {p['name']} ({p['club'] or '?'}) "
                    f"{m(p['cost'])} | pts {p['pts']:.2f} | own {owned}%"
                    + (" (C)" if p["captain"] else "") + ("  in squad" if p["in_squad"] else ""),
                    markup=False)
    console.print(f"computed in {r['elapsed']:.1f} s", markup=False)


@app.command("export")
def export_cmd(
    table: str = typer.Option("player_gw_enriched", "--table"),
    fmt: str = typer.Option("csv", "--format", help="csv or parquet"),
) -> None:
    """Write a table out as CSV or Parquet."""
    from .export import export

    conn = db.connect()
    path = export(conn, table, fmt)
    console.print(f"[green]wrote[/green] {path}")


@app.command("reparse-entry")
def reparse_entry() -> None:
    """Re-store the tracked team's picks, auto subs and transfers from the raw archive (no network).

    Needs REAL_FPL_ENTRY_ID and the raw archive, so in practice it runs on the
    server: a one-off after auto subs were added, or after any fix to the
    entry transforms.
    """
    from .config import entry_id

    eid = entry_id()
    if eid is None:
        console.print("[red]REAL_FPL_ENTRY_ID is not set[/red]")
        raise typer.Exit(1)
    conn = db.connect()
    db.init_db(conn)
    r = fpl_source.reparse_entry(conn, eid)
    console.print(f"[green]reparsed[/green] gameweeks {r['gameweeks']}: {r['auto_subs']} auto subs, "
                  f"{r['transfers']} transfers"
                  + (f", [yellow]{r['missing_files']} archive files missing[/yellow]"
                     if r["missing_files"] else ""))


@app.command("reparse-set-pieces")
def reparse_set_pieces(
    season: str = typer.Option(None, "--season", help="Season label, e.g. 2026-27 (default: current)."),
) -> None:
    """Fill set_piece_orders from the archived bootstrap fetches (no network; safe to re-run).

    Needs the raw archive, so in practice it runs on the server.
    """
    conn = db.connect()
    db.init_db(conn)
    r = fpl_source.reparse_set_pieces(conn, season)
    per = r["per_gameweek"]
    for gw in sorted(k for k in per if k is not None):
        console.print(f"GW{gw}: {per[gw]} fetch(es) stored", markup=False)
    if None in per:
        console.print(f"no current gameweek: {per[None]} fetch(es) stored", markup=False)
    console.print(f"[green]reparsed[/green] {r['season']}: {sum(per.values())} fetch(es)"
                  + (f", {r['other_season']} of another season skipped" if r["other_season"] else "")
                  + (f", [yellow]{r['missing_files']} archive files missing[/yellow]"
                     if r["missing_files"] else ""))


@app.command("serve")
def serve(
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload", help="Restart on code changes (development)."),
) -> None:
    """Run the web UI at http://localhost:PORT (read-only view of the database)."""
    import uvicorn

    try:
        db.connect(readonly=True).close()
    except Exception as exc:  # noqa: BLE001
        # Fail loudly rather than serve pages that all say "data refreshing".
        console.print(f"[red]cannot reach the database[/red] ({type(exc).__name__}) -- "
                      "is Postgres up (docker compose up -d) and REAL_FPL_DSN right?")
        raise typer.Exit(1)
    console.print(f"serving at [bold]http://localhost:{port}[/bold]")
    # 127.0.0.1, not 0.0.0.0: reachable from this machine only. The site has no
    # login, so it shouldn't be on the network until that's a deliberate choice.
    uvicorn.run("real_fpl.web.app:app", host="127.0.0.1", port=port, reload=reload)


@app.command("status")
def status() -> None:
    """Row counts and last fetch per source."""
    conn = db.connect()
    db.init_db(conn)

    t = Table("table", "rows")
    for name, count in db.table_counts(conn).items():
        t.add_row(name, f"{count:,}")
    console.print(t)

    rows = conn.execute(
        "SELECT source, COUNT(*) n, MAX(fetched_at) last FROM raw_fetches GROUP BY source"
    ).fetchall()
    if rows:
        t2 = Table("source", "fetches", "last fetch")
        for r in rows:
            t2.add_row(r["source"], f"{r['n']:,}", r["last"])
        console.print(t2)

    snaps = conn.execute(
        "SELECT COUNT(DISTINCT snapshot_ts) n, MIN(snapshot_ts) a, MAX(snapshot_ts) b "
        "FROM player_snapshots"
    ).fetchone()
    if snaps and snaps["n"]:
        console.print(f"snapshots: {snaps['n']} distinct timestamps, {snaps['a']} → {snaps['b']}")


if __name__ == "__main__":
    app()
