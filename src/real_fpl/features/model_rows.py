"""Features: target_rows plus everything known at the deadline, one row per match.

Same grain as target_rows (season, player, deadline t, fixture). Every feature
is measured "as of" `asof_fixture_id` -- the club's most recent finished match
before the deadline -- using running totals ordered by kickoff and cut off at
that match. Nothing from gameweek t onwards can reach a feature; the leakage
test in tests/test_features.py changes all of that data and checks that no
feature moves.

What is deliberately NOT here, and why:
  * FPL's fixture difficulty and team strength: FPL revises them during the
    season (196 of 380 fixtures changed between September and November), and
    the stored values are the latest ones -- the future leaking in.
  * Set-piece duties: only current values exist for past seasons. Todo.
  * Schedule-adjusted ratings are NOT in FEATURES: task 005 builds them (transform/ratings.py,
    the `team_ratings` table, the FEATURES_RATINGS / FEATURES_MATCH_XG / FEATURES_MATCH_XG_PLAIN
    columns) as an experiment against these plain averages, and no model reads them yet.

Feature groups:
  player   season-to-date rates (per match listed, per 90 played) and the last
           4 matches; price and position; position-aware defensive contribution
  team     the player's club: xG and goals, for and against, per match, season
           to date and last 6 matches
  opp      the same for this row's opponent, as of the same deadline
  match    horizon (how far ahead), home or away

Team xG is the sum of its players' xG in the match. Goals come from the score,
not from summing player goals, because own goals are credited to the other side.

Look-backs stay within a season in v1 (no carrying form over the summer), so
early-season rows rest on few matches; `n_listed` / `team_n` say how few.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import psycopg

from ..db import read_df
from ..transform import ratings
from . import target

TABLE = "model_rows"

# The model's inputs. Listed explicitly so Phase 3 can never pick up a target
# column (points, actual_minutes) or an id by accident.
FEATURES: tuple[str, ...] = (
    # match
    "horizon", "was_home",
    # player
    "position", "price", "n_listed", "n_apps",
    "minutes_pm", "start_rate", "points_pm", "bonus_pm", "bps_pm",
    "xg90", "xa90", "xgi90", "dc_hit_rate",
    "minutes_l4", "points_l4", "xgi90_l4",
    # team
    "team_n", "team_xg_for_pm", "team_xg_against_pm", "team_gf_pm", "team_ga_pm",
    "team_xg_for_l6", "team_xg_against_l6",
    # opponent
    "opp_n", "opp_xg_for_pm", "opp_xg_against_pm", "opp_gf_pm", "opp_ga_pm",
    "opp_xg_for_l6", "opp_xg_against_l6",
)

# The inputs of the v2 models (task 004), which predict points WITHOUT defensive-contribution
# (DC) points. DC points began in 2025-26, so "points per match" means something different
# before and after: a model trained on 2024-25 would read the higher 2025-26 level as better
# form. These are FEATURES with the DC part taken out of both points columns, and without
# dc_hit_rate, which goes into the separate DC formula instead (model/train.py: dc_rate).
_EX_DC = {"points_pm": "points_ex_dc_pm", "points_l4": "points_ex_dc_l4"}
FEATURES_EX_DC: tuple[str, ...] = tuple(
    _EX_DC.get(c, c) for c in FEATURES if c != "dc_hit_rate")

# Task 003b: his minutes in the last match, which the v3 models add. minutes_l4 is an average,
# so 90, 90, 90, 0 (just dropped) and 0, 90, 90, 90 (just back) look the same to the models.
# Kept out of FEATURES and FEATURES_EX_DC so v1 doesn't change. (A start streak was tried too
# and added too little: docs/modelling.md.)
FEATURES_LAST: tuple[str, ...] = ("minutes_last",)

# Task 005 (an experiment, kept out of FEATURES, FEATURES_EX_DC and FEATURES_LAST so v1-v3 don't
# change). All are measured at the row's decision_gw, `team` = the player's club, `opp` = this
# row's opponent. Ratings: transform/ratings.py, the table `team_ratings`.
#   A  the schedule-adjusted ratings themselves
#   B  the xG the ratings expect in the coming match: mu x att x def x (H at home, else 1/H)
#   C  the same formula with plain season averages in place of the ratings (no schedule
#      adjustment, no carry-over): B against C isolates what the adjustment adds
FEATURES_RATINGS: tuple[str, ...] = ("team_att", "team_def", "opp_att", "opp_def")
FEATURES_MATCH_XG: tuple[str, ...] = ("match_xg_for", "match_xg_against")
FEATURES_MATCH_XG_PLAIN: tuple[str, ...] = ("match_xg_for_plain", "match_xg_against_plain")

# What the DC formula reads: his own hits and appearances so far, and the hit share of his
# position. Not model features, but just as bound to the past, so the leakage test covers them.
DC_INPUTS: tuple[str, ...] = ("dc_hits", "dc_chances", "dc_prior")

# Defensive-contribution thresholds for the 2-point bonus: DEF need 10 (clearances,
# blocks, interceptions, tackles), MID and FWD need 12 (the same plus recoveries).
# GKP can't score it, so their rate is NULL, not 0. FWD was missing here until task
# 008: subtracting every other scoring item from total_points leaves exactly 2 for
# each forward appearance with 12 or more (10 of them by 2026-27 GW15), else 0.
DC_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12}
DC_POINTS = 2

STEPS: tuple[str, ...] = (
    # Defensive contribution per player per match, worked out once for everything below.
    # dc_hit is 1/0 when he played, his position can earn DC points and the stat was measured;
    # NULL otherwise (GKP, 2024-25, no minutes). dc_points is what it paid: never NULL, because
    # "couldn't earn any" and "earned none" both paid 0.
    f"""
    CREATE TEMP TABLE player_dc AS
    WITH h AS (
        SELECT g.season, g.opta_code, g.fpl_fixture_id, f.gameweek, sp.position,
               CASE WHEN g.minutes > 0 AND g.defensive_contribution IS NOT NULL THEN
                    CASE sp.position
                        WHEN 'DEF' THEN (g.defensive_contribution >= {DC_THRESHOLD['DEF']})::int
                        WHEN 'MID' THEN (g.defensive_contribution >= {DC_THRESHOLD['MID']})::int
                        WHEN 'FWD' THEN (g.defensive_contribution >= {DC_THRESHOLD['FWD']})::int
                    END
               END AS dc_hit
        FROM player_gw g
        JOIN fixtures f USING (season, fpl_fixture_id)
        JOIN settled_fixtures sf USING (season, fpl_fixture_id)
        LEFT JOIN season_players sp ON sp.season = g.season AND sp.opta_code = g.opta_code
    )
    SELECT *, {DC_POINTS} * COALESCE(dc_hit, 0) AS dc_points FROM h
    """,
    "CREATE INDEX ix_pd ON player_dc (season, opta_code, fpl_fixture_id)",
    "ANALYZE player_dc",

    # How often each position hits, over all appearances in gameweeks BEFORE the deadline.
    # The starting guess for a player with few matches of his own. NULL where nothing was
    # measured (GKP, 2024-25).
    """
    CREATE TEMP TABLE dc_position AS
    SELECT d.season, d.t, p.position, AVG(p.dc_hit::double precision) AS dc_prior
    FROM decisions d
    JOIN player_dc p ON p.season = d.season AND p.gameweek < d.t
    GROUP BY 1, 2, 3
    """,

    # Each player's listed matches in kickoff order, with running totals. The
    # row for match m holds his totals over every match up to and including m,
    # so joining on the as-of match gives "season so far, as of the deadline".
    f"""
    CREATE TEMP TABLE player_running AS
    WITH m AS (
        SELECT g.season, g.opta_code, g.fpl_fixture_id, f.kickoff_utc,
               g.minutes, g.starts, g.total_points, g.bonus, g.bps,
               g.expected_goals, g.expected_assists, g.expected_goal_involvements,
               g.value,
               d.dc_hit, d.dc_points
        FROM player_gw g
        JOIN fixtures f USING (season, fpl_fixture_id)
        -- Settled matches only. The as-of join below cuts the running totals off at a
        -- settled match, but a club's OLDER match can be unsettled while a newer one is
        -- settled (stats for the old one not fetched yet, or a rescheduled match with an
        -- early kickoff). Its pre-match 0-minute rows would then sit inside the running
        -- totals and drag every rate down with phantom zero-minute matches (n_listed,
        -- minutes_pm, points_pm, ...). Left out, it simply isn't part of the history.
        JOIN settled_fixtures sf USING (season, fpl_fixture_id)
        JOIN player_dc d USING (season, opta_code, fpl_fixture_id)
    )
    SELECT season, opta_code, fpl_fixture_id, value,
           minutes AS minutes_last,
           COUNT(*)                         OVER w  AS n_listed,
           COUNT(*) FILTER (WHERE minutes > 0) OVER w AS n_apps,
           SUM(minutes)                     OVER w  AS min_sum,
           SUM(starts)                      OVER w  AS starts_sum,
           SUM(total_points)                OVER w  AS pts_sum,
           SUM(total_points - dc_points)    OVER w  AS pts_ex_dc_sum,
           SUM(bonus)                       OVER w  AS bonus_sum,
           SUM(bps)                         OVER w  AS bps_sum,
           SUM(expected_goals)              OVER w  AS xg_sum,
           SUM(expected_assists)            OVER w  AS xa_sum,
           SUM(expected_goal_involvements)  OVER w  AS xgi_sum,
           SUM(dc_hit)                      OVER w  AS dc_hits,
           COUNT(dc_hit)                    OVER w  AS dc_chances,
           AVG(minutes::double precision)     OVER w4 AS minutes_l4,
           AVG(total_points::double precision) OVER w4 AS points_l4,
           AVG((total_points - dc_points)::double precision) OVER w4 AS points_ex_dc_l4,
           SUM(expected_goal_involvements)  OVER w4 AS xgi_l4_sum,
           SUM(minutes)                     OVER w4 AS min_l4_sum
    FROM m
    -- "Last 4" means his last 4 listed matches (ROWS), so a double gameweek
    -- counts as two. Every window ends at CURRENT ROW: the as-of match, never
    -- later. Widening it is exactly the leak the leakage test exists to catch.
    WINDOW w  AS (PARTITION BY season, opta_code ORDER BY kickoff_utc NULLS FIRST, fpl_fixture_id
                  ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
           w4 AS (PARTITION BY season, opta_code ORDER BY kickoff_utc NULLS FIRST, fpl_fixture_id
                  ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)
    """,
    "CREATE INDEX ix_pr ON player_running (season, opta_code, fpl_fixture_id)",
    "ANALYZE player_running",

    # One row per team per settled match: xG (summed from its players) and
    # goals (from the score), for and against.
    """
    CREATE TEMP TABLE team_match AS
    WITH txg AS (
        SELECT g.season, g.fpl_fixture_id,
               CASE WHEN g.was_home = 1 THEN f.team_h ELSE f.team_a END AS team,
               SUM(g.expected_goals) AS xg
        FROM player_gw g JOIN fixtures f USING (season, fpl_fixture_id)
        GROUP BY 1, 2, 3
    ),
    sides AS (
        SELECT season, fpl_fixture_id, gameweek, kickoff_utc, team_h AS team, team_a AS opp,
               1 AS is_home, team_h_score AS gf, team_a_score AS ga
        FROM fixtures JOIN settled_fixtures USING (season, fpl_fixture_id)
        UNION ALL
        SELECT season, fpl_fixture_id, gameweek, kickoff_utc, team_a, team_h,
               0, team_a_score, team_h_score
        FROM fixtures JOIN settled_fixtures USING (season, fpl_fixture_id)
    )
    SELECT s.season, s.fpl_fixture_id, s.gameweek, s.is_home, s.kickoff_utc, s.team, s.gf, s.ga,
           f.xg AS xg_for, a.xg AS xg_against
    FROM sides s
    LEFT JOIN txg f ON f.season = s.season AND f.fpl_fixture_id = s.fpl_fixture_id AND f.team = s.team
    LEFT JOIN txg a ON a.season = s.season AND a.fpl_fixture_id = s.fpl_fixture_id AND a.team = s.opp
    """,
    "ANALYZE team_match",
    """
    CREATE TEMP TABLE team_running AS
    SELECT season, team, fpl_fixture_id,
           COUNT(*)         OVER w  AS n,
           AVG(xg_for)      OVER w  AS xg_for_pm,
           AVG(xg_against)  OVER w  AS xg_against_pm,
           AVG(gf::double precision) OVER w AS gf_pm,
           AVG(ga::double precision) OVER w AS ga_pm,
           AVG(xg_for)      OVER w6 AS xg_for_l6,
           AVG(xg_against)  OVER w6 AS xg_against_l6
    FROM team_match
    WINDOW w  AS (PARTITION BY season, team ORDER BY kickoff_utc NULLS FIRST, fpl_fixture_id
                  ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
           w6 AS (PARTITION BY season, team ORDER BY kickoff_utc NULLS FIRST, fpl_fixture_id
                  ROWS BETWEEN 5 PRECEDING AND CURRENT ROW)
    """,
    "CREATE INDEX ix_tr ON team_running (season, team, fpl_fixture_id)",
    "ANALYZE team_running",
    "CREATE INDEX ix_tl ON team_latest (season, t, team)",
    "ANALYZE team_latest",
)

# Run after the ratings are in `team_ratings` (build_ratings), in the same transaction.
FINAL_STEPS: tuple[str, ...] = (
    f"DROP TABLE IF EXISTS {TABLE}",
    f"""
    CREATE TABLE {TABLE} AS
    SELECT
        r.season, r.opta_code, r.decision_gw, r.gameweek, r.horizon, r.fpl_fixture_id,
        r.team, r.opponent, r.was_home, r.kickoff_utc, r.asof_fixture_id,
        -- targets (never features)
        r.points, r.actual_minutes,
        -- points split in two (points = points_ex_dc + dc_points), NULL together with points.
        -- No stats row for a settled match (he left the club): 0 points, so 0 of each.
        CASE WHEN r.points IS NOT NULL THEN COALESCE(td.dc_points, 0) END AS dc_points,
        r.points - COALESCE(td.dc_points, 0)                   AS points_ex_dc,
        -- FPL's own expected points for this match: the baseline to beat, not a
        -- feature. FPL publishes it before the gameweek, so it is only fair for
        -- the coming gameweek (horizon 0); for later ones it wasn't known yet.
        CASE WHEN r.horizon = 0 THEN g.xp END AS baseline_fpl_xp,

        sp.position,
        -- Every computed column is DOUBLE PRECISION, and the arithmetic is done in doubles
        -- (not numeric): left alone, Postgres turns integer division and AVG into `numeric`,
        -- which reads back as Decimal and rounds differently from plain double maths.
        p.value::double precision / 10.0                       AS price,
        p.n_listed, p.n_apps,
        p.min_sum::double precision / p.n_listed               AS minutes_pm,
        p.starts_sum::double precision / p.n_listed            AS start_rate,
        p.pts_sum::double precision / p.n_listed               AS points_pm,
        p.pts_ex_dc_sum::double precision / p.n_listed         AS points_ex_dc_pm,
        p.bonus_sum::double precision / p.n_listed             AS bonus_pm,
        p.bps_sum::double precision / p.n_listed               AS bps_pm,
        90.0::double precision * p.xg_sum  / NULLIF(p.min_sum, 0)  AS xg90,
        90.0::double precision * p.xa_sum  / NULLIF(p.min_sum, 0)  AS xa90,
        90.0::double precision * p.xgi_sum / NULLIF(p.min_sum, 0)  AS xgi90,
        p.dc_hits::double precision / NULLIF(p.dc_chances, 0)  AS dc_hit_rate,
        -- the pieces of the DC formula (DC_INPUTS); hits is NULL when chances is 0
        COALESCE(p.dc_hits, 0) AS dc_hits, p.dc_chances, dp.dc_prior,
        p.minutes_l4, p.points_l4, p.points_ex_dc_l4,
        90.0::double precision * p.xgi_l4_sum / NULLIF(p.min_l4_sum, 0) AS xgi90_l4,
        p.minutes_last::double precision AS minutes_last,

        tr.n AS team_n, tr.xg_for_pm::double precision AS team_xg_for_pm,
        tr.xg_against_pm::double precision AS team_xg_against_pm,
        tr.gf_pm::double precision AS team_gf_pm, tr.ga_pm::double precision AS team_ga_pm,
        tr.xg_for_l6::double precision AS team_xg_for_l6,
        tr.xg_against_l6::double precision AS team_xg_against_l6,

        orr.n AS opp_n, orr.xg_for_pm::double precision AS opp_xg_for_pm,
        orr.xg_against_pm::double precision AS opp_xg_against_pm,
        orr.gf_pm::double precision AS opp_gf_pm, orr.ga_pm::double precision AS opp_ga_pm,
        orr.xg_for_l6::double precision AS opp_xg_for_l6,
        orr.xg_against_l6::double precision AS opp_xg_against_l6,

        -- task 005 (experiment columns, see FEATURES_RATINGS and below). The ratings are those
        -- fitted on matches before r.decision_gw; mu and H are the league level at that deadline.
        tra.att AS team_att, tra.def AS team_def, ora.att AS opp_att, ora.def AS opp_def,
        tra.mu * tra.att * ora.def
            * CASE WHEN r.was_home = 1 THEN tra.home ELSE 1.0 / tra.home END   AS match_xg_for,
        tra.mu * ora.att * tra.def
            * CASE WHEN r.was_home = 1 THEN 1.0 / tra.home ELSE tra.home END   AS match_xg_against,
        -- C: the same formula with att = pm / mu (plain averages as of the same deadline)
        tra.mu * (tr.xg_for_pm::double precision / NULLIF(tra.mu, 0))
            * (orr.xg_against_pm::double precision / NULLIF(tra.mu, 0))
            * CASE WHEN r.was_home = 1 THEN tra.home ELSE 1.0 / tra.home END   AS match_xg_for_plain,
        tra.mu * (orr.xg_for_pm::double precision / NULLIF(tra.mu, 0))
            * (tr.xg_against_pm::double precision / NULLIF(tra.mu, 0))
            * CASE WHEN r.was_home = 1 THEN 1.0 / tra.home ELSE tra.home END   AS match_xg_against_plain
    FROM target_rows r
    -- his totals up to and including the as-of match (eligibility guarantees a row)
    JOIN player_running p
      ON p.season = r.season AND p.opta_code = r.opta_code AND p.fpl_fixture_id = r.asof_fixture_id
    LEFT JOIN season_players sp
      ON sp.season = r.season AND sp.opta_code = r.opta_code
    LEFT JOIN team_running tr
      ON tr.season = r.season AND tr.team = r.team AND tr.fpl_fixture_id = r.asof_fixture_id
    -- the opponent as of the same deadline: its own most recent match before t
    LEFT JOIN team_latest otl
      ON otl.season = r.season AND otl.t = r.decision_gw AND otl.team = r.opponent
    LEFT JOIN team_running orr
      ON orr.season = r.season AND orr.team = r.opponent AND orr.fpl_fixture_id = otl.fpl_fixture_id
    LEFT JOIN player_gw g
      ON g.season = r.season AND g.gameweek = r.gameweek
     AND g.opta_code = r.opta_code AND g.fpl_fixture_id = r.fpl_fixture_id
    -- DC points of the match being predicted: target side
    LEFT JOIN player_dc td
      ON td.season = r.season AND td.opta_code = r.opta_code AND td.fpl_fixture_id = r.fpl_fixture_id
    LEFT JOIN dc_position dp
      ON dp.season = r.season AND dp.t = r.decision_gw AND dp.position = sp.position
    -- the club's and the opponent's ratings at this deadline (NULL where there are none)
    LEFT JOIN team_ratings tra
      ON tra.season = r.season AND tra.t = r.decision_gw AND tra.team = r.team
    LEFT JOIN team_ratings ora
      ON ora.season = r.season AND ora.t = r.decision_gw AND ora.team = r.opponent
    """,
    # Same key as target_rows: a join that fans out would fail loudly here.
    f"CREATE UNIQUE INDEX ix_{TABLE}_key ON {TABLE} (season, opta_code, decision_gw, fpl_fixture_id)",
)

RATINGS_TABLE = "team_ratings"
RATINGS_SCHEMA = f"""
DROP TABLE IF EXISTS {RATINGS_TABLE};
CREATE TABLE {RATINGS_TABLE} (
    season      TEXT    NOT NULL,
    t           INTEGER NOT NULL,   -- fitted on matches with gameweek < t
    team        INTEGER NOT NULL,   -- fpl_team_id of that season
    pl_team_id  INTEGER,            -- the club across seasons; NULL if the club has none
    att         DOUBLE PRECISION NOT NULL,
    def         DOUBLE PRECISION NOT NULL,
    mu          DOUBLE PRECISION NOT NULL,  -- league mean xG per side at t
    home        DOUBLE PRECISION NOT NULL,  -- H: a home side creates H x, an away side 1/H x
    n_matches   INTEGER NOT NULL,           -- the club's matches before t that went into the fit
    PRIMARY KEY (season, t, team)
);
"""


def build_ratings(conn: psycopg.Connection) -> int:
    """Fit the ratings for every season in the data (2023-24 on) and write `team_ratings`.

    Reads the temp tables team_match and decisions, so it runs between STEPS and FINAL_STEPS and
    in the same transaction as model_rows. Pure maths lives in transform/ratings.py.
    """
    tm = read_df(conn, "SELECT season, fpl_fixture_id, gameweek, team, is_home, xg_for FROM team_match")
    sides = ratings.attach_opponent(tm)
    teams = read_df(conn, "SELECT season, fpl_team_id AS team, pl_team_id FROM teams")
    ts = read_df(conn, "SELECT season, t FROM decisions")
    # K and RHO are read here, at call time, so a test can set them
    r = ratings.rate_seasons(sides, teams, ts, k=ratings.K, rho=ratings.RHO)
    conn.execute(RATINGS_SCHEMA)
    rows = [(a.season, int(a.t), int(a.team), None if pd.isna(a.pl_team_id) else int(a.pl_team_id),
             float(a.att), float(a.def_), float(a.mu), float(a.home), int(a.n_matches))
            for a in r.rename(columns={"def": "def_"}).itertuples(index=False)]
    with conn.cursor() as cur:
        cur.executemany(f"INSERT INTO {RATINGS_TABLE} VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)", rows)
    return len(rows)


TEMP_TABLES = ("player_dc", "dc_position", "player_running", "team_match", "team_running")


def build_all(conn: psycopg.Connection, now: datetime | None = None) -> dict[str, int]:
    """Rebuild target_rows, then model_rows on top of it. `now`: see build_target."""
    n_target = target.build_target(conn, keep_temp=True, now=now)
    try:
        for t in TEMP_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS pg_temp.{t}")
        for step in STEPS:
            conn.execute(step)
        build_ratings(conn)
        for step in FINAL_STEPS:
            conn.execute(step)
        for t in TEMP_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS pg_temp.{t}")
        target.drop_temp(conn)
        conn.commit()          # one transaction for both tables; see build_target
    except BaseException:
        conn.rollback()
        raise
    n_model = conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    return {target.TABLE: n_target, TABLE: n_model}
