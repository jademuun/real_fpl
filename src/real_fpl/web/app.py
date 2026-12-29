"""The web UI: a small FastAPI app that renders HTML pages from the database.

How one page view works, end to end:

  1. The browser asks for a URL, e.g.  GET /?pos=MID&sort=price
  2. FastAPI finds the *route* (a function below decorated with @app.get) whose
     path matches, and turns the query string into typed function arguments.
  3. The route calls a function in queries.py, which runs SQL and returns dicts.
  4. The route hands those dicts to a Jinja *template* (templates/*.html), which
     fills them into HTML.
  5. That HTML goes back to the browser as the response. The browser then fetches
     the CSS/JS the page links to from /static.

No JavaScript app, no JSON API: the server does all the work and sends finished
HTML. htmx (templates/base.html) adds the one bit of interactivity, re-fetching
only the table when a filter changes.
"""

from __future__ import annotations

import psycopg
from pathlib import Path
from typing import Iterator
from urllib.parse import urlencode

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from markdown_it import MarkdownIt

from .. import db, freehit
from ..config import DSN, PROJECT_ROOT, load_config
from ..transform import difficulty, set_pieces
from . import queries, stats
from .teams import kit_id, kit_sprite, team_style

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")

# FPL's status codes, as served in the bootstrap snapshot.
STATUS = {
    "a": ("Available", "ok"),
    "d": ("Doubtful", "warn"),
    "i": ("Injured", "bad"),
    "s": ("Suspended", "bad"),
    "u": ("Unavailable", "bad"),
    "n": ("Not in squad", "bad"),
}


def _status(code: str | None) -> tuple[str, str]:
    return STATUS.get(code or "", ("", ""))


templates.env.globals["status"] = _status
templates.env.globals["if_plays_version"] = queries.IF_PLAYS_VERSION
templates.env.globals["team_style"] = team_style
templates.env.globals["kit_id"] = kit_id


# How many gameweeks of fixtures My team and the Stats lists show. The model
# predicts 3 ahead; 5 shows a bit further, which is what transfer planning needs.
N_FIXTURE_GWS = 5
# How many of the easiest-fixture clubs the Best fixtures page lists players for.
CLUB_CHOICES = (3, 5, 10)
# The `sp` filter's select: (value, label). The values are the keys of set_pieces.FILTERS.
SP_CHOICES = (("", "Set pieces: any player"), ("any", "any role"), ("penalties", "penalties"),
              ("corners", "corners"), ("free_kicks", "free kicks"))
# Rows on the Risers page: past the first screenfuls the changes are noise.
RISERS_SHOWN = 40

# Read once at import, not per photo: a players page renders hundreds.
PHOTO_URLS: list[str] = load_config().get("photos", [])


def _photo_urls(opta_code: str | None) -> list[str]:
    if not opta_code:
        return []
    code = opta_code.removeprefix("p")
    return [u.format(code=code) for u in PHOTO_URLS]


templates.env.globals["photo_urls"] = _photo_urls


def _static(name: str) -> str:
    """/static/<name>?v=<last modified time>.

    Browsers cache CSS and JS, so after a change the page can keep the old
    look until a hard refresh. A version in the URL that changes whenever the
    file does makes the browser see a new address and fetch it fresh. Read per
    request (a stat call, microseconds), so --reload development picks it up.
    """
    try:
        v = int((HERE / "static" / name).stat().st_mtime)
    except OSError:
        return f"/static/{name}"
    return f"/static/{name}?v={v}"


templates.env.globals["static"] = _static
# Built once at import: the shirts never change while the server runs.
templates.env.globals["kit_sprite"] = kit_sprite()

README = PROJECT_ROOT / "README.md"


def _markdown() -> MarkdownIt:
    """A Markdown renderer close to what GitHub shows for the README.

    html=False: raw HTML inside the Markdown is escaped, not passed through.
    The README is our own file, but a renderer that can't emit <script> is one
    less thing to think about.

    Fenced ```mermaid blocks are left for mermaid.js to draw in the browser,
    which is how GitHub renders the README's pipeline diagram too.
    """
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    default_fence = md.renderer.rules.get("fence")

    def fence(tokens, idx, options, env):
        token = tokens[idx]
        if token.info.strip() == "mermaid":
            return f'<pre class="mermaid">{md.utils.escapeHtml(token.content)}</pre>\n'
        return default_fence(tokens, idx, options, env)

    md.renderer.rules["fence"] = fence
    return md


MARKDOWN = _markdown()


def _optional_int(value: str | None) -> int | None:
    # HTML forms send an empty string for "no choice", which FastAPI would
    # reject as an int, so optional numeric filters arrive as text and are
    # converted here.
    try:
        return int(value) if value else None
    except ValueError:
        return None


def _optional_float(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


class DatabaseUnavailable(Exception):
    """The database could not be reached at all (container down or restarting)."""


# Temporary states that get the 503 page instead of a crash: a table that is gone mid-rebuild,
# or locked behind the rebuild's DROP TABLE past the session's 5 s lock_timeout.
# Checked by exception class: message text changes between versions and languages.
REFRESHING = (psycopg.errors.UndefinedTable, psycopg.errors.LockNotAvailable)


# The two parts of Best fixtures: (side, heading, what the heading's players are, positions).
PARTS = (
    (difficulty.ATTACK, "Attack: midfielders and forwards", "attack", ("MID", "FWD")),
    (difficulty.DEFENCE, "Defence: defenders and goalkeepers", "defence", ("DEF", "GKP")),
)


def create_app(dsn: str | None = None, season: str | None = None) -> FastAPI:
    """Build the app. Tests pass their own database (a DSN) and season."""
    dsn = dsn or DSN
    season = season or load_config()["current_season"]

    app = FastAPI(title="real_fpl")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    @app.exception_handler(psycopg.Error)
    @app.exception_handler(DatabaseUnavailable)
    def data_refreshing(request: Request, exc: Exception):
        """Show "data refreshing" instead of a crash while the DB is being rebuilt.

        The model worktree drops and rebuilds derived tables (target_rows,
        predictions) for a few seconds at a time, and pull-db.sh swaps in a whole
        new database. A page that lands in that window finds a missing table, a
        table locked behind the rebuild, or no database to connect to. That is a
        normal, temporary state, so it gets a 503 ("try again shortly") page.
        Any other database error is a real bug and is re-raised.
        """
        if isinstance(exc, (DatabaseUnavailable, *REFRESHING)):
            return templates.TemplateResponse(
                request, "refreshing.html", {"season": season}, status_code=503,
                headers={"Retry-After": "5"},
            )
        raise exc

    def get_conn() -> Iterator[psycopg.Connection]:
        """One read-only connection per request, closed when the request ends.

        A read-only session is the safety catch: the UI only reads, so the server
        itself refuses its writes. It can't then trip the player_snapshots triggers
        or change the laptop's copy of the database by accident. The session also
        waits at most 5 s behind a rebuild's lock (lock_timeout), which is usually
        long enough to ride it out.
        """
        try:
            conn = db.connect(dsn, readonly=True)
        except psycopg.OperationalError as exc:
            raise DatabaseUnavailable(str(exc)) from None
        try:
            yield conn
        finally:
            conn.close()

    @app.get("/", response_class=HTMLResponse)
    def home_page(request: Request, conn: psycopg.Connection = Depends(get_conn)):
        return templates.TemplateResponse(
            request, "home.html",
            {
                "season": season,
                "stats": queries.site_stats(conn, season),
                "next_gw": queries.next_gameweek(conn, season),
                "in_form": queries.in_form(conn, season),
                "news": queries.latest_news(conn, season),
                "pred": queries.live_predictions(conn, season),
            },
        )

    @app.get("/about", response_class=HTMLResponse)
    def about_page(request: Request):
        # Read on every request, not once at startup: edit README.md and reload
        # the page to see it. It is one small file, so this costs nothing.
        html = MARKDOWN.render(README.read_text(encoding="utf-8"))
        return templates.TemplateResponse(
            request, "about.html", {"season": season, "readme_html": html}
        )

    def _set_pieces(conn, sp_param: str | None):
        """Set-piece context shared by four pages (task 007a): badges per player, the first-choice
        line for pitch cards, whether there is data at all, the chosen filter and a function that
        keeps only the players matching it. Unknown filter value or no data = no filter."""
        sp = queries.set_piece_view(conn, season)
        players = sp["players"] if sp else {}
        chosen = sp_param if sp and sp_param in set_pieces.FILTERS else ""

        def keep(code: str | None) -> bool:
            return not chosen or set_pieces.has_role(players.get(code), chosen)

        return {"sp": {c: set_pieces.badges(i) for c, i in players.items()},
                "sp_first": {c: set_pieces.first_choice(i) for c, i in players.items()},
                "sp_on": sp is not None, "sp_filter": chosen, "sp_choices": SP_CHOICES,
                "marks": queries.news_marks(conn, season)}, keep

    @app.get("/players", response_class=HTMLResponse)
    def players_page(
        request: Request,
        pos: str | None = None,
        team: str | None = None,
        q: str | None = None,
        max_price: str | None = None,
        sp: str | None = None,
        sort: str = queries.DEFAULT_SORT,
        dir: str = "desc",
        conn: psycopg.Connection = Depends(get_conn),
    ):
        filters = {
            "pos": pos if pos in queries.POSITIONS else "",
            "team": _optional_int(team),
            "q": (q or "").strip(),
            "max_price": _optional_float(max_price),
        }
        sp_ctx, sp_keep = _set_pieces(conn, sp)
        filters["sp"] = sp_ctx["sp_filter"]
        pred = queries.live_predictions(conn, season)
        if sort not in queries.SORTS or (sort == "pred" and not pred):
            sort = queries.DEFAULT_SORT
        desc = dir != "asc"

        players = queries.latest_players(
            conn, season,
            pos=filters["pos"] or None, team=filters["team"], q=filters["q"] or None,
            max_price=filters["max_price"], sort=sort, desc=desc, pred=pred,
        )
        players = [p for p in players if sp_keep(p["opta_code"])]

        def sort_url(col: str) -> str:
            """Link for a column header: same filters, sorted by `col`.

            Clicking the column already sorted on flips the direction. Names
            start A-Z; numbers start high-to-low, which is what you want first.
            """
            if col == sort:
                new_dir = "asc" if desc else "desc"
            else:
                new_dir = "asc" if col in ("name", "team", "pos") else "desc"
            params = {k: v for k, v in filters.items() if v not in (None, "")}
            params.update(sort=col, dir=new_dir)
            return "/players?" + urlencode(params)

        # The scatter plots exactly the rows in the table, so filtering the
        # table (say, to MIDs under £7m) re-draws the chart for that group too.
        scatter = [
            {"x": p["price"], "y": p["total_points"], "name": p["web_name"],
             "team": p["team"], "pos": p["position"], "code": p["opta_code"]}
            for p in players
            if p["price"] is not None and p["total_points"] is not None
        ]
        context = {
            "scatter": scatter,
            "players": players, "filters": filters, "sort": sort, "desc": desc,
            "sort_url": sort_url, "positions": queries.POSITIONS,
            "teams": queries.teams(conn, season), "season": season,
            "snapshot_ts": queries.latest_snapshot_ts(conn, season),
            "pred": pred, **sp_ctx,
        }
        # Same URL, two answers. A normal visit gets the whole page. When htmx
        # makes the request (a filter changed), it sends the HX-Request header
        # and only wants the table, which it swaps into the page in place.
        if request.headers.get("HX-Request"):
            return templates.TemplateResponse(request, "_players_table.html", context)
        return templates.TemplateResponse(request, "players.html", context)

    @app.get("/player/{opta_code}", response_class=HTMLResponse)
    def player_page(
        request: Request,
        opta_code: str,
        # `season` is already taken by the current season above, so the URL's
        # ?season= is read into a differently named argument.
        season_param: str | None = Query(None, alias="season"),
        conn: psycopg.Connection = Depends(get_conn),
    ):
        header = queries.player_header(conn, opta_code, season)
        if header is None:
            raise HTTPException(status_code=404, detail="No such player")

        seasons = queries.player_seasons(conn, opta_code)
        shown = season_param if season_param in seasons else (seasons[0] if seasons else season)
        matches = queries.player_gameweeks(conn, opta_code, shown)
        pred = queries.live_predictions(conn, season)
        sp = queries.set_piece_view(conn, season)
        mine = sp["players"].get(opta_code) if sp else None
        return templates.TemplateResponse(
            request, "player.html",
            {
                "sp_on": sp is not None,
                "marks": queries.news_marks(conn, season),
                "sp_badges_list": set_pieces.badges(mine),
                "sp_history": set_pieces.history_lines(mine),
                "sp_gaps": set_pieces.gap_note(sp["gaps"]) if sp else "",
                "p": header, "seasons": seasons, "shown": shown, "season": season,
                "context": queries.player_season_context(conn, opta_code, shown),
                "matches": matches,
                "chart": queries.per_gameweek_series(matches),
                "pred": pred,
                "predictions": (
                    queries.player_predictions(conn, opta_code, season, pred) if pred else []
                ),
            },
        )

    def _next_fixtures(conn, codes, pred, n: int = N_FIXTURE_GWS):
        """The next n gameweeks' fixtures for these players, from the upcoming
        gameweek. Returns ({code: entries}, [gameweek numbers])."""
        start = queries.upcoming_gameweek(conn, season)
        if start is None:            # season over: nothing left to show
            return {}, []
        gws = [gw for gw in range(start, start + n) if gw <= 38]
        return queries.player_fixtures(conn, season, codes, start, len(gws), pred), gws

    @app.get("/team", response_class=HTMLResponse)
    def team_page(
        request: Request,
        entry: str | None = None,
        conn: psycopg.Connection = Depends(get_conn),
    ):
        # The UI never needs the manager's FPL id: it shows whichever team the
        # server fetched (newest gameweek). ?entry= only matters if several
        # teams are ever stored.
        pred = queries.live_predictions(conn, season)
        squad = queries.my_team(conn, season, pred, _optional_int(entry))
        verdicts, fixtures, fx_gws = {}, {}, []
        gap = queries.prediction_gap(pred, queries.upcoming_gameweek(conn, season))
        if squad:
            codes = {p["opta_code"] for p in squad["picks"] if p["opta_code"]}
            verdicts = stats.verdicts(queries.season_totals(conn, season), codes)
            fixtures, fx_gws = _next_fixtures(conn, codes, pred)
        sp_ctx, _ = _set_pieces(conn, None)
        return templates.TemplateResponse(
            request, "team.html",
            {**sp_ctx, "season": season, "squad": squad, "pred": pred, "verdicts": verdicts,
             "fixtures": fixtures, "fx_gws": fx_gws, "gap": gap},
        )

    @app.get("/team/free-hit", response_class=HTMLResponse)
    def free_hit_page(
        request: Request,
        gw: str | None = None,
        team: str | None = None,
        conn: psycopg.Connection = Depends(get_conn),
    ):
        # Computed on demand, not stored: `train` stays about the model (it must not depend on
        # the tracked team) and a change in config/advice.yaml shows on the next load. It uses
        # the request's read-only connection, so a missing table or a lock reaches the
        # data_refreshing handler like on every other page.
        ctx = {"season": season, "result": None, "error": None}
        try:
            result = freehit.solve(conn)
        except freehit.NoData as exc:
            return templates.TemplateResponse(request, "free_hit.html", {**ctx, "error": str(exc)})
        except psycopg.errors.UndefinedColumn:
            # Predictions built before pred_points_if_plays existed (My team copes without it).
            return templates.TemplateResponse(request, "free_hit.html", {
                **ctx, "error": "predictions need a rebuild (`build-features` + `train`)"})
        gws = [r["gw"] for r in result["gameweeks"]]
        g = _optional_int(gw)
        g = g if g in gws else (result["show_gw"] or gws[0])  # show_gw is None if no week has a legal team
        team = team if team in ("main", "diff") else "main"
        row = next(r for r in result["gameweeks"] if r["gw"] == g)
        chosen = row[team]
        players = chosen["players"] if chosen else []
        pos_order = ["GKP", "DEF", "MID", "FWD"]
        lines = [[p for p in players if not p["bench"] and p["position"] == pos] for pos in pos_order]
        bench = [p for p in players if p["bench"]]
        kept = sum(1 for p in players if p["in_squad"])
        spent = sum(p["cost"] for p in players)
        return templates.TemplateResponse(request, "free_hit.html", {
            **ctx, "result": result, "gw": g, "team": team, "row": row, "chosen": chosen,
            "lines": lines, "bench": bench, "kept": kept, "spent": spent,
        })

    @app.get("/predictions", response_class=HTMLResponse)
    def predictions_page(
        request: Request,
        model: str | None = None,
        pos: str | None = None,
        sort: str = "total",
        sp: str | None = None,
        conn: psycopg.Connection = Depends(get_conn),
    ):
        sp_ctx, sp_keep = _set_pieces(conn, sp)
        models = queries.model_versions(conn, season)
        pred = queries.live_predictions(conn, season, model)
        table = None
        if pred:
            table = queries.predictions_table(
                conn, season, pred, pos if pos in queries.POSITIONS else None
            )
            # Sorting in Python: the pivoted columns don't exist in SQL.
            keys = {
                "total": lambda r: r["total"],
                "per_m": lambda r: r["per_m"] or 0,
                "gw0": lambda r: (r["cells"][0] or {}).get("pred", 0),
                "gw1": lambda r: (r["cells"][1] or {}).get("pred", 0),
                "gw2": lambda r: (r["cells"][2] or {}).get("pred", 0),
                "price": lambda r: r["price"] or 0,
            }
            sort = sort if sort in keys else "total"
            table["rows"] = [r for r in table["rows"] if sp_keep(r["opta_code"])]
            table["rows"].sort(key=keys[sort], reverse=True)
        return templates.TemplateResponse(
            request, "predictions.html",
            {**sp_ctx, "season": season, "pred": pred, "models": models, "table": table,
             "pos": pos if pos in queries.POSITIONS else "", "sort": sort,
             "positions": queries.POSITIONS},
        )

    @app.get("/stats", response_class=HTMLResponse)
    def stats_page(
        request: Request,
        season_param: str | None = Query(None, alias="season"),
        pos: str | None = None,
        min_minutes: str | None = None,
        hl: str | None = None,
        conn: psycopg.Connection = Depends(get_conn),
    ):
        seasons = queries.stat_seasons(conn)
        # The current squad: highlighted in a past season too, which answers
        # "how did my players do last year?".
        mine = queries.squad_codes(conn, season)
        hl = hl if hl in stats.HIGHLIGHTS else "best"
        if hl == "mine" and not mine:
            hl = "best"
        shown = season_param if season_param in seasons else season
        pos = pos if pos in queries.POSITIONS else ""
        # Clamp: 0 would let 5-minute cameos dominate the per-90 charts, and
        # a huge value would leave nobody to fit a line through.
        mins = max(0, min(_optional_int(min_minutes) or 270, 3000))
        rows = queries.season_totals(conn, shown, pos or None)
        result = stats.analyse(rows, min_minutes=mins, highlight=hl, mine=mine)
        fit = result["value"]["fit"]
        # Fixtures only for players named in a list: one query for all of them.
        listed = {p["code"] for group in (
            result["value"]["over"],
            result["minutes"]["nailed"], result["minutes"]["part_timers"],
            result["xgi"]["over"], result["xgi"]["due"]) for p in group}
        # Fixtures only, no predictions: Stats is about what players have done;
        # the predictions live on My team, Predictions and Best fixtures.
        fixtures, fx_gws = _next_fixtures(conn, listed, pred=None)
        chart_data = {
            "value": {k: result["value"][k] for k in ("points", "band")},
            "minutes": {"points": result["minutes"]["points"],
                        "median_per90": result["minutes"]["median_per90"],
                        "recent_n": queries.RECENT_MATCHES},
            "xgi": {"points": result["xgi"]["points"]},
            "hl": hl,
        }
        return templates.TemplateResponse(
            request, "stats.html",
            {"season": season, "shown": shown, "seasons": seasons, "pos": pos,
             "positions": queries.POSITIONS, "min_minutes": mins,
             "r": result, "fit": fit, "chart_data": chart_data,
             "hl": hl, "has_team": bool(mine), "fixtures": fixtures, "fx_gws": fx_gws,
             "nailed": stats.NAILED, "part_time": stats.PART_TIME,
             "recent_n": queries.RECENT_MATCHES, "shortfall_min": stats.SHORTFALL_MIN},
        )

    @app.get("/best-fixtures", response_class=HTMLResponse)
    def best_fixtures_page(
        request: Request,
        pos: str | None = None,
        clubs: str | None = None,
        side: str | None = None,
        conn: psycopg.Connection = Depends(get_conn),
    ):
        """Clubs ranked by how easy their next gameweeks are, and from the
        easiest ones the players with the most predicted points: two parts, attack (MID and
        FWD, ranked by attack difficulty) and defence (DEF and GKP, by defence difficulty),
        each ranking the clubs on its own.

        Current season only, by design: the fixtures are this season's, so
        pairing them with another season's form would mix two things.
        """
        pos = pos if pos in queries.POSITIONS else ""
        # `side` only decides the "All clubs" table at the bottom, and only without a position:
        # a chosen position shows its own part and its own side, anything but "defence" is attack.
        side = difficulty.side_for(pos) if pos else (difficulty.DEFENCE if side == difficulty.DEFENCE
                                                     else difficulty.ATTACK)
        n_clubs = _optional_int(clubs) or 3
        n_clubs = n_clubs if n_clubs in CLUB_CHOICES else 3
        upcoming = queries.upcoming_gameweek(conn, season)
        ranking, parts, fixtures, fx_gws = [], [], {}, []
        pred = queries.live_predictions(conn, season)
        pred_gws: list[int] = []
        has_ratings = bool(queries.ratings_for(conn, season))
        if upcoming is not None:
            # All 20 ranked (k=20) for each side: the table shows every club of its side; only
            # the top n_clubs of a part get a list of players.
            by_side = {s_: queries.easiest_teams(conn, season, upcoming, N_FIXTURE_GWS, k=20, side=s_)
                       for s_ in difficulty.SIDES}
            ranking = by_side[side]
            # z is fitted on ALL positions, also when one is chosen, so a player's z is the same
            # here as on Stats (the filter used to narrow the fit and move every z).
            rows = queries.season_totals(conn, season)
            result = stats.analyse(rows, highlight="none")
            # Only gameweeks from the upcoming one on: if the model hasn't been
            # rerun since the last deadline, a gameweek already played must not
            # count towards "what he will score".
            predicted: dict[str, float] = {}
            if pred:
                table = queries.predictions_table(conn, season, pred, None)
                pred_gws = [gw for gw in table["gameweeks"] if gw >= upcoming]
                first = table["gameweeks"].index(pred_gws[0]) if pred_gws else 0
                for r in table["rows"]:
                    cells = [c for c in r["cells"][first:] if c] if pred_gws else []
                    if cells:
                        predicted[r["opta_code"]] = sum(c["pred"] for c in cells)
            if not predicted:
                pred_gws = []        # nothing to show: the page says it is ordered by z
            codes: set[str] = set()
            for part_side, title, label, positions in PARTS:
                if pos and pos not in positions:
                    continue
                top = [t for t in by_side[part_side] if t["ranked"]][:n_clubs]
                players = stats.best_buys_by_team(
                    rows, result["value"]["points"], predicted,
                    [t["short_name"] for t in top], positions=(pos,) if pos else positions)
                codes |= {p["code"] for group in players.values() for p in group}
                parts.append({"side": part_side, "title": title, "label": label,
                              "top": top, "players": players})
            fixtures, fx_gws = _next_fixtures(conn, codes, pred)
        sp_ctx, _ = _set_pieces(conn, None)
        return templates.TemplateResponse(
            request, "best_fixtures.html",
            {**sp_ctx, "season": season, "ranking": ranking, "n_clubs": n_clubs,
             "club_choices": CLUB_CHOICES, "parts": parts, "fixtures": fixtures,
             "fx_gws": fx_gws, "pred": pred, "pred_gws": pred_gws, "pos": pos,
             "positions": queries.POSITIONS, "side": side, "has_ratings": has_ratings,
             "gap": queries.prediction_gap(pred, upcoming)},
        )

    @app.get("/risers", response_class=HTMLResponse)
    def risers_page(
        request: Request,
        pos: str | None = None,
        conn: psycopg.Connection = Depends(get_conn),
    ):
        """Players of one position whose last 3 club matches beat their earlier ones."""
        pos = pos if pos in queries.POSITIONS else "MID"
        kappa = queries.clean_sheet_kappa(conn, season)
        rows = stats.risers(queries.risers_input(conn, season), pos, kappa)[:RISERS_SHOWN]
        fixtures, fx_gws = _next_fixtures(conn, {r["code"] for r in rows}, pred=None, n=3)
        sp = queries.set_piece_view(conn, season)
        return templates.TemplateResponse(
            request, "risers.html",
            {"sp": {c: set_pieces.badges(i) for c, i in sp["players"].items()} if sp else {},
             "sp_gained": {c: t for c, i in sp["players"].items()
                           if (t := set_pieces.gained_tip(i))} if sp else {},
             "sp_on": sp is not None, "marks": queries.news_marks(conn, season),
             "season": season, "rows": rows, "pos": pos, "positions": queries.POSITIONS,
             "kappa": kappa, "fixtures": fixtures, "fx_gws": fx_gws})

    @app.get("/fixtures", response_class=HTMLResponse)
    def fixtures_page(
        request: Request,
        start: str | None = None,
        side: str | None = None,
        conn: psycopg.Connection = Depends(get_conn),
    ):
        side = difficulty.DEFENCE if side == difficulty.DEFENCE else difficulty.ATTACK
        n_gw = 5
        next_gw = queries.next_gameweek(conn, season) or 1
        from_gw = _optional_int(start) or next_gw
        from_gw = max(1, min(from_gw, 38 - n_gw + 1))
        grid = queries.fixture_grid(conn, season, from_gw, n_gw, side)
        return templates.TemplateResponse(
            request, "fixtures.html",
            {"grid": grid, "season": season, "from_gw": from_gw, "n_gw": n_gw,
             "next_gw": next_gw, "side": side},
        )

    return app


# What `uvicorn real_fpl.web.app:app` imports. Building it opens no database:
# connections are made per request, so importing this module is cheap and safe.
app = create_app()
