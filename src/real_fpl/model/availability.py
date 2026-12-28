"""FPL's injury/suspension flag as a rule on top of the model (LEARNING §26).

`chance_of_playing_next_round` is the best "will he play?" signal there is, and
minutes dominate the model (§25). It can't be a *learned* feature yet: snapshots
only began in September 2026, so the training seasons have none (question 3 of
§26). So instead of learning from it we apply it as a rule:

    adjusted = prediction x chance / 100      (0% -> 0, 75% -> x0.75)

which needs no training data. Once a season of snapshots exists it can become a
real feature and the model can learn how much a 75% flag actually costs.

Which snapshot, without leaking the future: every snapshot records FPL's
*current* gameweek, and FPL moves "current" on at each deadline. So a snapshot
with gameweek = t-1 was taken after GW t-1's deadline and before GW t's, and
its "next round" is GW t. The latest such snapshot is the newest flag anyone
deciding before GW t could have seen. A snapshot with gameweek = t was taken
after the deadline: using it would be the leak this rule must not have.
"""

from __future__ import annotations

import psycopg

import numpy as np
import pandas as pd

from ..db import read_df
from ..transform import news as news_text

# The flag is about the next round, so it applies to horizon 0 -- except
# status 'u' (unavailable: mostly left the club or loaned out), who doesn't come
# back, so his flag applies to all three gameweeks. Chosen on the 2026-27
# deadlines with snapshots (LEARNING §28): applying every flag to all horizons
# had the lowest squared error, but only by predicting a flat 0 for injured
# players two weeks out, and 22% of those were back and scoring; the Poisson
# deviance, which punishes a confident 0 that turns out wrong, more than
# doubled. This rule beat no adjustment on both measures. Evidence for
# horizons 1-2 is one deadline (GW4) so far: re-check as more finish.
#
# Task 009 adds one case: when FPL's news gives a return date ("Suspended until 2 Jan",
# "Expected back 16 Jan"), the flag also applies to every match kicking off BEFORE that date,
# at any horizon, and a dated flag with no chance number means out (0). Before such a date the
# player really was out (injuries 52 of 55, suspensions 27 of 27 on 2026-27); after it only
# 11 of 69 played the club's next match, so the date is a lower bound and rows after it are NOT
# raised: they keep today's rule. Undated flags (unknown return, N% chance) are unchanged.
# kickoff_utc is today's value, not the one known at the deadline, so a match moved after the
# snapshot can enter or leave a date's cover in the 2026-27 scores.
HORIZONS = (0,)
GONE = ("u",)


def chances(conn: psycopg.Connection) -> pd.DataFrame:
    """One row per (season, decision_gw, opta_code) that has a snapshot before
    that deadline: the newest one, its chance (0-100), status, news text and time.

    chance_next is NULL when FPL has no concern: that means "fit", not 0%.
    """
    return read_df(
        conn,
        """
        WITH latest AS (
            SELECT season, gameweek, MAX(snapshot_ts) AS snapshot_ts
            FROM player_snapshots
            WHERE season IS NOT NULL AND gameweek IS NOT NULL
            GROUP BY season, gameweek
        )
        SELECT s.season, s.gameweek + 1 AS decision_gw, s.opta_code,
               s.chance_of_playing_next_round AS chance_next, s.status, s.news, s.snapshot_ts
        FROM player_snapshots s
        JOIN latest l USING (season, gameweek, snapshot_ts)
        """,
    )


def _covered(out_until, kickoff, index) -> pd.Series:
    """True where the row's fixture kicks off before the stated return date (no kickoff or no
    date: False). Both may be text or datetimes."""
    ou = pd.to_datetime(pd.Series(out_until, index=index), utc=True)
    ko = pd.to_datetime(pd.Series(kickoff, index=index), utc=True)
    return (ko < ou).fillna(False).astype(bool)


def factor(chance_next: pd.Series, horizon: pd.Series, status: pd.Series,
           out_until, kickoff, horizons=HORIZONS, gone=GONE) -> pd.Series:
    """Multiplier per row: chance/100 where the flag applies, else 1.

    It applies within `horizons`, at any horizon for a status in `gone`, and (task 009) to a
    fixture that kicks off before `out_until`, where a missing chance means 0 (a dated flag is
    out). Elsewhere a missing chance (no snapshot for that deadline, or FPL has no concern)
    leaves the prediction unchanged.
    """
    covered = _covered(out_until, kickoff, chance_next.index)
    f = (chance_next / 100).where(chance_next.notna(), np.where(covered, 0.0, 1.0))
    applies = horizon.isin(horizons) | status.isin(gone) | covered
    return f.where(applies, 1.0).astype(float)


def cap(p: pd.Series, chance_next: pd.Series, horizon: pd.Series, status: pd.Series,
        out_until, kickoff, horizons=HORIZONS, gone=GONE) -> pd.Series:
    """min(p, chance/100) where the flag applies, p unchanged elsewhere.

    Why it exists, next to `factor`: P(plays) from the model already reflects
    some of the reasons a player might be flagged (a poor run of minutes), so
    multiplying by chance/100 can count the same doubt twice. The cap treats
    FPL's number as a ceiling instead: a 75% flag on a player the model gives
    40% stays 40%. Same applicability rule as `factor`.
    """
    ceiling = factor(chance_next, horizon, status, out_until, kickoff, horizons, gone)
    return pd.Series(np.minimum(p, ceiling), index=p.index)


def attach(df: pd.DataFrame, conn: psycopg.Connection) -> pd.DataFrame:
    """df plus `chance_next`, `status` and `out_until` (NaN/NaT where there is no snapshot
    before the deadline, or no date in the news).

    Not model features: they're kept out of FEATURES and only used by the rule
    and the report's "flagged" group. `out_until` is read from the snapshot's own news with
    the snapshot's own time as "now", so it is point-in-time.
    """
    c = chances(conn)
    c["out_until"] = pd.to_datetime(
        [news_text.out_until(n, t) for n, t in zip(c["news"], c["snapshot_ts"])], utc=True)
    c = c[["season", "decision_gw", "opta_code", "chance_next", "status", "out_until"]]
    c = c.rename(columns={"status": "flag_status"})
    return df.merge(c, on=["season", "decision_gw", "opta_code"], how="left")
