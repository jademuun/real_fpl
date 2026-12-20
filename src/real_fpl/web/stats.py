"""The statistics behind the Stats page, written out by hand.

No numpy/scipy on purpose: each formula is a few lines, and seeing them is
the point. Everything here is a pure function on plain lists, like
transform/, so it is tested directly against numbers worked out by hand.

Three tools, one per chart:

1. linear_fit + prediction_band  (points vs price)
   Fit the straight line that best explains points from price (ordinary
   least squares). The line is the *baseline*: what a player at that price
   typically scores. The band around it is a 95% *prediction interval*: if
   players scattered around the line the way they do in this data, about 19
   in 20 would land inside it. Those outside are outliers worth a look.

2. residual_z  (how far outside the band)
   A player's distance from the line in units of the line's typical miss:
   z = +2 means "two standard errors above the baseline". |z| > 1.96 is the
   same as "outside the 95% band".

3. poisson_p  (xGI vs actual goal contributions)
   Goals and assists are rare counts, and counts of rare events follow a
   Poisson distribution. If a player's chances were worth xGI = 4.0, the
   number of goals+assists he "should" get varies a lot by pure luck: 2 or 6
   are both quite normal. poisson_p asks: if he were an exactly average
   finisher, how surprising is what he actually got? A small p (< 0.05) means
   "unlikely to be luck alone"; a large one means "this could easily be
   noise, expect it to even out".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# 97.5th percentile of the normal distribution: ±1.96 standard errors covers
# 95%. (With dozens of players, the t-distribution's value is within 2% of this.)
Z95 = 1.96


@dataclass(frozen=True)
class Fit:
    slope: float
    intercept: float
    s: float        # residual standard deviation: the line's typical miss
    n: int
    xbar: float
    sxx: float      # sum of squared x deviations: how spread out the prices are

    def predict(self, x: float) -> float:
        return self.intercept + self.slope * x


def linear_fit(xs: list[float], ys: list[float]) -> Fit | None:
    """Ordinary least squares: the line minimising the squared vertical misses.

    Returns None if there are too few points (or all at one price) to fit a
    line and measure the scatter around it.
    """
    n = len(xs)
    if n < 3:
        return None
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    if sxx == 0:
        return None
    sxy = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = ybar - slope * xbar
    # n - 2, not n: two numbers (slope, intercept) were estimated from the
    # same data, which makes the raw misses look a little smaller than they are.
    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    s = math.sqrt(sse / (n - 2))
    return Fit(slope, intercept, s, n, xbar, sxx)


def _se_pred(fit: Fit, x: float) -> float:
    """Standard error for predicting ONE new player at price x.

    Two sources of uncertainty: the player's own scatter around the line (the
    "1"), and the line itself being an estimate, which is shakier at the
    extremes of the price range than in the middle (the other two terms).
    That's why the band widens towards the most expensive players.
    """
    return fit.s * math.sqrt(1 + 1 / fit.n + (x - fit.xbar) ** 2 / fit.sxx)


def prediction_band(fit: Fit, x: float, z: float = Z95) -> tuple[float, float]:
    centre = fit.predict(x)
    half = z * _se_pred(fit, x)
    return centre - half, centre + half


def residual_z(fit: Fit, x: float, y: float) -> float:
    return (y - fit.predict(x)) / _se_pred(fit, x)


def poisson_cdf(k: int, mu: float) -> float:
    """P(X <= k) for X ~ Poisson(mu), summed term by term."""
    if k < 0:
        return 0.0
    if mu <= 0:
        return 1.0
    term = math.exp(-mu)  # P(X = 0)
    total = term
    for i in range(1, k + 1):
        term *= mu / i     # P(X = i) from P(X = i-1), no factorials needed
        total += term
    return min(total, 1.0)


def poisson_p(observed: int, expected: float) -> float:
    """Two-sided p-value: how surprising is `observed` if the truth is `expected`?

    Takes the tail on the side the player is on (above or below his xGI) and
    doubles it, so over- and under-performance are judged by the same rule.
    """
    if expected <= 0:
        return 1.0 if observed == 0 else 0.0
    if observed >= expected:
        tail = 1 - poisson_cdf(observed - 1, expected)   # P(X >= observed)
    else:
        tail = poisson_cdf(observed, expected)           # P(X <= observed)
    return min(1.0, 2 * tail)


def median(values: list[float]) -> float | None:
    if not values:
        return None
    v = sorted(values)
    mid = len(v) // 2
    return v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2


# --- turning season rows into the three charts -------------------------------

def _point(r: dict, x: float, y: float, **extra) -> dict:
    return {"x": round(x, 3), "y": round(y, 3), "name": r["web_name"], "team": r["team"],
            "pos": r["position"], "code": r["opta_code"], **extra}


# Which dots the charts colour and label. The rest are drawn faded: with ~300
# players a scatter is a cloud, and the story is in a handful of names.
HIGHLIGHTS = ("best", "mine", "none")


# Minutes thresholds, as a share of the minutes a player could have played.
# Under 60%: he misses a lot of football (FPL's own appearance-points line).
# 80%+: a regular starter. Not 90%: one ban or a knock shouldn't disqualify.
PART_TIME = 60
NAILED = 80


# "Returns on the way" needs a player at least this many G+A behind his xGI.
SHORTFALL_MIN = 1.0

# FPL statuses meaning "can't play": injured, suspended, unavailable (e.g.
# on loan or left), not in the squad. Doubtful ("d") is NOT out: he often
# plays, so he stays in the lists with his chance of playing shown.
OUT = ("i", "s", "u", "n")


def _recent(r: dict) -> tuple[int, int]:
    """(minutes, minutes he could have played) over his club's last few
    matches, or the whole season's when the row has no recent figures (a
    hand-built test row, or a player with no matches)."""
    if r.get("recent_available") is not None:
        return r.get("recent_minutes") or 0, r["recent_available"]
    return r["minutes"] or 0, r["available"] or 0


def _mark(*groups: list[dict]) -> None:
    """Tag the chosen points in place. `hl` is read by stats.js; a point in
    no group keeps hl=None and is drawn faded."""
    for group in groups:
        for p in group:
            p["hl"] = "best"


def analyse(
    rows: list[dict],
    min_minutes: int = 270,
    n_list: int = 8,
    *,
    highlight: str = "best",
    mine: set[str] | None = None,
    n_show: int = 8,
) -> dict:
    """Everything the Stats page draws, from season_totals() rows.

    Players under `min_minutes` are left out of all three charts. Per-90
    numbers from a 20-minute cameo are mostly noise (one goal in 20 minutes
    is "4.5 goals per 90"), and a fit dominated by those would describe
    nobody. 270 = three full matches.

    `highlight` only changes which dots are tagged for display: "best" tags the
    players in each chart's lists (n_show per list), "mine" tags the codes in `mine` (the
    user's squad), "none" tags nobody. The fit, band, median and p-values are
    always computed from *every* qualifying player. Fitting the line through
    only the highlighted players would be circular: they were chosen for being
    far from the line, so the line would bend towards them.
    """
    played = [r for r in rows if (r["minutes"] or 0) >= min_minutes]

    # 1. Points vs price ------------------------------------------------------
    priced = [r for r in played if r["price"] is not None]
    fit = linear_fit([r["price"] for r in priced], [r["points"] for r in priced])
    value_pts, value_band, over = [], [], []
    if fit:
        for r in priced:
            z = residual_z(fit, r["price"], r["points"])
            p = _point(r, r["price"], r["points"], z=round(z, 2),
                       expected=round(fit.predict(r["price"]), 1))
            value_pts.append(p)
            if z > Z95:
                over.append(p)
        lo_x = min(r["price"] for r in priced)
        hi_x = max(r["price"] for r in priced)
        steps = 24
        for i in range(steps + 1):
            x = lo_x + (hi_x - lo_x) * i / steps
            lo, hi = prediction_band(fit, x)
            value_band.append({"x": round(x, 2), "fit": round(fit.predict(x), 2),
                               "lo": round(lo, 2), "hi": round(hi, 2)})
    over.sort(key=lambda p: -p["z"])

    # 2. Minutes: does he play NOW (last 5 club matches, matches he was
    # flagged out for not counted) vs how he scores when he does (whole
    # season: 5 matches is too few minutes for a steady points-per-90).
    minutes_pts = []
    for r in played:
        mins, avail = _recent(r)
        if avail:
            share = 100 * mins / avail
            per90 = 90 * r["points"] / r["minutes"]
            minutes_pts.append(_point(r, share, per90, price=r["price"],
                                      minutes=r["minutes"], starts=r["starts"],
                                      season_share=round(100 * r["minutes"] / r["available"], 1)
                                      if r["available"] else None,
                                      flagged_out=r.get("recent_flagged_out") or 0,
                                      status=r.get("status"), chance=r.get("chance"),
                                      news=r.get("news")))
    med_per90 = median([p["y"] for p in minutes_pts])
    # Two corners worth naming. Top left: scores well when on the pitch, but
    # often isn't -- in FPL a player earns nothing on the bench, so those
    # points/90 are mostly out of reach: probably avoid. Top right: plays
    # nearly every minute *and* scores above the median -- the ones to own.
    # Players out right now (injured, suspended...) are in neither list: a
    # rotation verdict means nothing for someone who can't play at all. They
    # are listed separately, so they don't silently vanish.
    above_median = [p for p in minutes_pts if med_per90 is not None and p["y"] > med_per90]
    out_now = sorted((p for p in above_median if p["status"] in OUT), key=lambda p: -p["y"])
    available = [p for p in above_median if p["status"] not in OUT]
    part_timers = sorted((p for p in available if p["x"] < PART_TIME), key=lambda p: -p["y"])
    nailed = sorted((p for p in available if p["x"] >= NAILED), key=lambda p: -p["y"])

    # 3. xGI per 90 vs actual (G+A) per 90 -----------------------------------
    # Goalkeepers left out: their xGI is ~0 and would pile up in the corner.
    xgi_pts, finishing_over = [], []
    for r in played:
        if r["position"] == "GKP" or r["xgi"] is None:
            continue
        ga = (r["goals"] or 0) + (r["assists"] or 0)
        p_value = poisson_p(ga, r["xgi"])
        # Recent share, as in the minutes lists: "does he play now?"
        mins, avail = _recent(r)
        share = 100 * mins / avail if avail else 0
        p = _point(r, 90 * r["xgi"] / r["minutes"], 90 * ga / r["minutes"],
                   ga=ga, xgi=round(r["xgi"], 2), p=round(p_value, 3),
                   share=round(share, 1), shortfall=round(r["xgi"] - ga, 2),
                   status=r.get("status"), chance=r.get("chance"), news=r.get("news"))
        xgi_pts.append(p)
        if p_value < 0.05 and ga > r["xgi"]:
            finishing_over.append(p)
    finishing_over.sort(key=lambda p: p["p"])
    # "Returns on the way": the hopeful mirror of running hot, chosen for
    # usefulness rather than by the Poisson test (below xGI at p < 0.05 almost
    # never fires with such small counts). Chance quality predicts future
    # goals better than past goals do, so a player getting big chances but
    # behind on G+A should catch up. Rules:
    #   - at least SHORTFALL_MIN G+A behind his xGI: a 0.1 gap is just noise;
    #   - plays now (PART_TIME+ of recent minutes) and isn't out injured or
    #     suspended: it's a list of players to buy, so they must be able to play;
    #   - most chances (total xGI) first: the more chances, the more returns.
    due = sorted(
        (p for p in xgi_pts
         if p["shortfall"] >= SHORTFALL_MIN and p["share"] >= PART_TIME
         and p["status"] not in OUT),
        key=lambda p: -p["xgi"],
    )

    for pts in (value_pts, minutes_pts, xgi_pts):
        for p in pts:
            p["hl"] = None
    if highlight == "mine":
        for pts in (value_pts, minutes_pts, xgi_pts):
            for p in pts:
                if p["code"] in (mine or set()):
                    p["hl"] = "mine"
    elif highlight == "best":
        # The named dots are the players in the lists under each chart, so the
        # chart and the lists tell the same story. No "worst" names: nobody
        # needs a label to know a faded dot at the bottom isn't worth buying.
        _mark(over)   # all of them: the list shows all of them too
        _mark(nailed[:n_show], part_timers[:n_show])
        _mark(finishing_over[:n_show], due[:n_show])

    return {
        "n_players": len(played),
        "value": {"points": value_pts, "band": value_band, "over": over,
                  "n_over": len(over),
                  "fit": fit},
        "minutes": {"points": minutes_pts, "median_per90": med_per90,
                    "part_timers": part_timers[:n_list], "nailed": nailed[:n_list],
                    "n_part_timers": len(part_timers), "n_nailed": len(nailed),
                    "out_now": out_now},
        "xgi": {"points": xgi_pts, "over": finishing_over[:n_list], "due": due[:n_list], "n_due": len(due),
                "n_over": len(finishing_over)},
    }


def best_buys_by_team(
    rows: list[dict],
    value_points: list[dict],
    predicted: dict[str, float] | None,
    team_shorts: list[str],
    n: int = 5,
    positions: tuple[str, ...] | None = None,
) -> dict[str, list[dict]]:
    """For each club, the players to buy from it: the n with the most
    predicted points over the coming gameweeks.

    `positions` (None = all) is applied before the limit of n, so "5 MID and FWD" means five
    of those, not five players of whom some happen to be MID or FWD. It never changes `z`: the
    caller fits `value_points` on all positions, so a player's z is the same as on Stats.

    Why predictions and not z: z says who has scored more than his price
    "should" so far, which is history. The prediction already folds in form,
    minutes, the opponent and the injury flag, so mixing any of those back in
    would count them twice. z, minutes, xGI/90 and ownership are therefore
    columns for the reader, never a filter or a sort key (except as the
    tie-breaker, and as the whole order in the fallback below).

    `rows` are season_totals() rows; `value_points` is analyse()["value"]
    ["points"] (z exists only for players with enough minutes); `predicted`
    maps opta_code to a summed prediction. Without predictions (None or
    empty) the order falls back to z, highest first. Players ruled out
    (OUT) are left out; doubtful ones stay, with their flag.
    """
    z_by = {p["code"]: p["z"] for p in value_points}
    by_pred = bool(predicted)
    out: dict[str, list[dict]] = {}
    for short in team_shorts:
        picked = []
        for r in rows:
            if r["team"] != short or r.get("status") in OUT:
                continue
            if positions is not None and r["position"] not in positions:
                continue
            code = r["opta_code"]
            mins, avail = _recent(r)
            played = r["minutes"] or 0
            picked.append({
                "code": code, "name": r["web_name"], "pos": r["position"],
                "price": r.get("now_price"), "owned": r.get("owned"),
                "status": r.get("status"), "chance": r.get("chance"), "news": r.get("news"),
                "pred": (predicted or {}).get(code),
                "z": z_by.get(code),
                "share": 100 * mins / avail if avail else None,
                "xgi90": (90 * r["xgi"] / played
                          if r["position"] != "GKP" and r["xgi"] is not None and played >= 270
                          else None),
            })

        def z_key(p):           # higher z first, no z last
            return (p["z"] is None, -(p["z"] or 0))
        if by_pred:
            picked.sort(key=lambda p: (p["pred"] is None, -(p["pred"] or 0), *z_key(p), p["name"]))
        else:
            picked.sort(key=lambda p: (*z_key(p), p["name"]))
        out[short] = picked[:n]
    return out


def verdicts(rows: list[dict], codes: set[str], min_minutes: int = 270) -> dict[str, dict]:
    """Each of `codes` measured against the players in his own position.

    For the My team page: one analyse() per position, so a defender's points
    are compared with defenders' (each position earns points differently and
    has its own price-to-points line), then the squad's players are picked out.
    A player under `min_minutes` isn't in any chart and gets no verdict.
    """
    out: dict[str, dict] = {}
    for pos in ("GKP", "DEF", "MID", "FWD"):
        group = [r for r in rows if r["position"] == pos]
        if not any(r["opta_code"] in codes for r in group):
            continue
        r = analyse(group, min_minutes=min_minutes, highlight="none")
        n = r["n_players"]
        for p in r["value"]["points"]:
            if p["code"] in codes:
                out.setdefault(p["code"], {"n": n})["value"] = p
        for p in r["minutes"]["points"]:
            if p["code"] in codes:
                out.setdefault(p["code"], {"n": n})["minutes"] = {
                    **p, "median": r["minutes"]["median_per90"]}
        for p in r["xgi"]["points"]:
            if p["code"] in codes:
                out.setdefault(p["code"], {"n": n})["xgi"] = p
    for v in out.values():
        v["flags"] = _flags(v)
    return out


def _flags(v: dict) -> list[tuple[str, str]]:
    """Plain-words reading of a verdict, as (text, tone) pairs for badges.

    Thresholds are deliberately loose: |z| >= 1 is "clearly off the line"
    (about 1 player in 3 is), not the band's strict 1.96, because a squad of
    15 would otherwise show almost no flags. The finishing flag keeps p < 0.05,
    since there "is it luck?" is the whole question.
    """
    flags = []
    val = v.get("value")
    if val and val["z"] >= 1:
        flags.append(("beats his price", "ok"))
    elif val and val["z"] <= -1:
        flags.append(("below his price", "bad"))
    mins = v.get("minutes")
    if mins and mins["x"] < 60:
        flags.append(("rotation risk", "warn"))
    x = v.get("xgi")
    if x and x["p"] < 0.05:
        if x["ga"] > x["xgi"]:
            flags.append(("finishing above his chances: may cool", "warn"))
        else:
            flags.append(("finishing below his chances: may pick up", "ok"))
    return flags


def risers(players: list[dict], pos: str = "MID", kappa: float = 1.0) -> list[dict]:
    """Players of one position whose expected output just rose: last 3 club
    matches (the window W) vs. all his club's earlier matches this season (B).

    Each input player is a dict with `pos` and `matches`: one dict for EVERY
    match his club has played this season, oldest first, with keys
    min (minutes), pts, xgi (expected goal involvements), g (goals), a (assists),
    xgc (expected_goals_conceded: opponent xG while he was on the pitch) and
    cs (actual clean sheet, 0/1). A match he missed is all zeros and still
    counts in |M|: missing games count against him. Other keys pass through.

    For a set M of club matches, with m_j minutes, x_j xGI,
    lambda_j xGC:

      MID / FWD:  X(M) = sum_j x_j / |M|         (expected GI per club match)
                  score = dX = X(W) - X(B)
      DEF / GKP:  C(M) = kappa * 4 * sum_j [m_j >= 60] * exp(-lambda_j) / |M|
                  score = dC = C(W) - C(B)
      shown, never ranked:  G+A and clean sheets actually collected in W (outcome, mostly luck)

    X is minutes share x xGI/90, so it captures "plays more" and "does more
    when he plays" without a minimum-minutes rule. exp(-lambda) is P(0 goals)
    under Poisson(lambda): its conditional mean removes finishing luck, so it is
    far less noisy than actual clean sheets. kappa (clean sheets / sum of
    exp(-lambda) over DEF+GKP full matches this season) rescales it to the real
    clean-sheet rate, since exp(-lambda) runs high. 4 = clean-sheet points.

    Role / rate split (revision 3, midpoint / Shapley split): the delta always
    splits exactly into "plays more" (Role) and "does more when he plays"
    (Rate / Defence). The cross term ds*dr is shared equally between the two,
    so neither a thin baseline rate (sub cameos) nor a thin window rate can
    decide the story on its own, and swapping W and B just flips both signs.
      MID / FWD:  s = minutes / (90 |M|),  r = xGI per 90 (= 90 sum x / sum m)
                  X = s r, so   dX = Role + Rate with
                  Role = (s_W - s_B)(r_B + r_W)/2,   Rate = (r_W - r_B)(s_B + s_W)/2
                  if s_B = 0 (no baseline minutes): r_B := r_W (all Role).
      DEF / GKP:  s60 = share of club matches with m >= 60,
                  p = mean of exp(-lambda_j) over those matches;  C = 4 kappa s60 p
                  Role    = 4 kappa (s60_W - s60_B)(p_B + p_W)/2
                  Defence = 4 kappa (p_W - p_B)(s60_B + s60_W)/2
                  if s60_B = 0: p_B := p_W (all Role); if s60_W = 0: p_W := p_B
                  (Defence 0).

    Injury badge (a marker, never used for ranking): each match dict may carry
    `status`, FPL's flag from the newest snapshot before that match's gameweek
    deadline (None = no snapshot). `injury_run` = the longest run of consecutive
    baseline club matches with 0 minutes and status 'i' or 's'; a None status or
    a match he played ends the run. Badge when injury_run >= 2. One flagged miss
    among many unknown ones (a snapshot gap, e.g. Emegha) is too thin to call
    an injury return.
    """
    # The club's last 3 matches: reacts quickly to a new starter, before the
    # price has moved. The cost is noise (one big game is a third of the window),
    # which is accepted.
    WINDOW = 3
    # Baseline needs 4+ earlier matches, otherwise "earlier" is mostly noise
    # (and early in the season there is nothing to compare with at all).
    MIN_BASELINE_MATCHES = 4
    # The xGI/90 and xGC/90 columns need 120 minutes in each period: a bit over
    # one full game plus a sub appearance. Trade-off: more players get a number,
    # but it is noisier, since one game can look like a change in quality.
    MIN_MINUTES_PER90 = 120
    defensive = pos in ("DEF", "GKP")

    def total(rows, key):
        return sum(m[key] or 0 for m in rows)

    def score(rows):
        if defensive:
            return kappa * 4 * sum(
                math.exp(-(m["xgc"] or 0.0)) for m in rows if m["min"] >= 60) / len(rows)
        return total(rows, "xgi") / len(rows)

    def per90(rows, key, minutes):
        return total(rows, key) / minutes * 90

    def split_mid(win, base):
        """(role, rate) for MID/FWD; role + rate == X(W) - X(B)."""
        w_m, b_m = total(win, "min"), total(base, "min")
        s_w, s_b = w_m / (90 * len(win)), b_m / (90 * len(base))
        r_w = per90(win, "xgi", w_m) if w_m else 0.0
        r_b = per90(base, "xgi", b_m) if b_m else r_w
        return (s_w - s_b) * (r_b + r_w) / 2, (r_w - r_b) * (s_b + s_w) / 2

    def split_def(win, base):
        """(role, defence) for DEF/GKP; role + defence == C(W) - C(B)."""
        def part(rows):
            full = [m for m in rows if m["min"] >= 60]
            s60 = len(full) / len(rows)
            p = sum(math.exp(-(m["xgc"] or 0.0)) for m in full) / len(full) if full else None
            return s60, p
        (s_w, p_w), (s_b, p_b) = part(win), part(base)
        if p_b is None:
            p_b = p_w if p_w is not None else 0.0
        if p_w is None:
            p_w = p_b
        return (4 * kappa * (s_w - s_b) * (p_b + p_w) / 2,
                4 * kappa * (p_w - p_b) * (s_b + s_w) / 2)

    out = []
    for p in players:
        if p.get("pos") != pos:
            continue
        ms = p["matches"]
        base, win = ms[:-WINDOW], ms[-WINDOW:]
        if len(base) < MIN_BASELINE_MATCHES or len(win) < WINDOW:
            continue
        w_min, b_min = total(win, "min"), total(base, "min")
        if w_min == 0:          # not playing lately: not a riser
            continue
        row = {
            **{k: v for k, v in p.items() if k != "matches"},
            "score_base": score(base),
            "score_win": score(win),
            "score_delta": score(win) - score(base),
            "goals_win": total(win, "g"),
            "assists_win": total(win, "a"),
            "minutes_share": w_min / (90 * len(win)),
            "minutes_share_base": b_min / (90 * len(base)),
            "minutes_share_delta": w_min / (90 * len(win)) - b_min / (90 * len(base)),
        }
        row["role"], row["rate"] = (split_def if defensive else split_mid)(win, base)
        run = best = 0
        for m in base:
            run = run + 1 if m["min"] == 0 and m.get("status") in ("i", "s") else 0
            best = max(best, run)
        row["injury_run"], row["back_from_injury"] = best, best >= 2
        if not defensive:
            row["xgi90_base"] = per90(base, "xgi", b_min) if b_min >= MIN_MINUTES_PER90 else None
            row["xgi90_win"] = per90(win, "xgi", w_min) if w_min >= MIN_MINUTES_PER90 else None
        if defensive:
            row["xgc90_base"] = per90(base, "xgc", b_min) if b_min >= MIN_MINUTES_PER90 else None
            row["xgc90_win"] = per90(win, "xgc", w_min) if w_min >= MIN_MINUTES_PER90 else None
            row["cs_win"] = total(win, "cs")
        out.append(row)
    out.sort(key=lambda r: r["score_delta"], reverse=True)
    return out
