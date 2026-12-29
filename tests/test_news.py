"""transform/news.py: return dates in FPL's news, the gameweeks they cover, yellow-card bans."""

from datetime import datetime, timezone

import pytest

from real_fpl.transform import news


def utc(y, m, d):
    return datetime(y, m, d, tzinfo=timezone.utc)


@pytest.mark.parametrize("text, seen, want", [
    ("Suspended until 2 Jan", "2026-12-28T19:33:13+00:00", utc(2027, 1, 2)),   # next year
    ("Hamstring injury - Expected back 16 Jan", "2027-01-05T08:00:00+00:00", utc(2027, 1, 16)),
    ("Ineligible to face parent club - Expected back 4 Jan", "2026-12-28T08:00:00Z",
     utc(2027, 1, 4)),
    ("Ankle injury - Unknown return date", "2026-12-28T08:00:00Z", None),
    ("Knock - 75% chance of playing", "2026-12-28T08:00:00Z", None),
    ("Loaned to Leeds", "2026-12-28T08:00:00Z", None),
    (None, "2026-12-28T08:00:00Z", None),
    # stale: seen 20 days after the date, still this year and in the past
    ("Calf injury - Expected back 10 Dec", "2026-12-30T08:00:00Z", utc(2026, 12, 10)),
])
def test_out_until(text, seen, want):
    assert news.out_until(text, seen) == want


def test_a_date_more_than_six_months_ahead_is_ignored():
    # 20 Oct seen on 28 Dec would resolve to next October: a very stale text, not believed
    assert news.out_until("Expected back 20 Oct", "2026-12-28T08:00:00Z") is None
    assert news.out_until("Expected back 16 Jan", "2026-12-28T08:00:00Z") == utc(2027, 1, 16)


def fx(gw, kick):
    return {"gameweek": gw, "kickoff_utc": kick}


def test_missed_gameweeks_with_a_double_gameweek():
    fixtures = [fx(19, "2027-01-02T15:00:00Z"), fx(20, "2027-01-10T15:00:00Z"),
                fx(20, "2027-01-12T19:45:00Z"), fx(21, "2027-01-20T15:00:00Z"),
                fx(22, None)]
    # date between the two GW20 matches: GW19 and GW20 (once), not 21
    assert news.missed_gameweeks(utc(2027, 1, 11), fixtures) == [19, 20]
    assert news.missed_gameweeks(utc(2027, 1, 1), fixtures) == []
    assert news.missed_gameweeks(utc(2027, 2, 1), fixtures) == [19, 20, 21]


def test_labels():
    assert news.gw_text([19, 20]) == "GW19-20"
    assert news.gw_text([19, 21]) == "GW19, 21"
    assert news.gw_text([19]) == "GW19"
    assert news.out_label(utc(2027, 1, 16), [19, 20]) == "out until 16 Jan · misses GW19-20"
    assert news.out_label(utc(2027, 1, 16), []) == "out until 16 Jan"
    assert news.out_label(utc(2027, 1, 16), [19, 20], short=True) == "out until 16 Jan"


@pytest.mark.parametrize("yellows, played, want", [
    (4, 17, (5, 19)), (4, 19, None), (9, 25, (10, 32)), (9, 32, None),
    (14, 35, (15, 38)), (14, 38, None), (3, 10, None), (5, 10, None),
])
def test_yellow_risk(yellows, played, want):
    assert news.yellow_risk(yellows, played) == want


def test_yellow_tip():
    assert news.yellow_tip(4, (5, 19)) == (
        "4 yellow cards: a 5th before his club's 19th league match means a one-match ban")
