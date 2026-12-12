# 011a: Risers polish: xGI/90 column, G+A split, stricter injury badge

Status: review   ·   Area: ui   ·   Model tier: sonnet (planned with the main agent 2026-12-12)

## Goal
Three follow-ups to 011 (Risers v2), agreed with the human after using the page. Numbered "a"
because they are small changes to 011's page, not a new feature.

## Context

### 1. xGI/90 column (MID / FWD only)
The Rate column is ≈ Δ(xGI per 90) scaled by minutes share. Without the per-90 numbers you
can't see *why* Rate is what it is, so show them: **"xGI/90" = before → now**, e.g. "0.21→0.70",
placed right after **Mins**. Uses the per-90 minutes rule below, and shows "–" for the whole cell
if either period is under it (same as the xGC/90 cell). Header tooltip: "Expected goal
involvements per 90 minutes he played, before → in the last 3 club matches. Needs 160+ minutes
in each period, else –".

### Per-90 minimum: 180 → 160 minutes
`MIN_MINUTES_PER90` in `risers()` (`src/real_fpl/web/stats.py`) goes from 180 to **160**, for
both xGI/90 and the existing DEF/GKP xGC/90. 160 still means about two games' worth, but a
starter subbed off around 80' in two of the three window matches now gets a number. Update
the comment above the constant, and the xGC/90 header tooltip ("180+" → "160+").

### 2. G+A shown as "goals + assists"
The G+A cell shows **"2 + 1"** (goals in the last 3, assists in the last 3) instead of the sum.
In `risers_input()` (`src/real_fpl/web/queries.py`) put `g` and `a` into each match dict in
place of `gi`, including the zero dict for missed matches. In `risers()` replace `gi_win` with
`goals_win` and `assists_win`. Header tooltip: "Actual goals + assists in the last 3 club
matches (not used for ranking: mostly luck)". `gi` disappears; check nothing else reads it
(`grep -rn '"gi"\|gi_win' src tests`).

### 3. Injury badge: 2 consecutive flagged misses
**Why it changes:** Emegha (Chelsea FWD) showed "⟲ back from injury" because of 1 data point.
He missed 9 baseline matches, but snapshots exist only on 2026-09-11 (GW3) and from 2026-11-26
(GW11) onward: a server gap that can't be backfilled, since FPL serves only the current status.
His only matched status was 'i' before GW4 ("Hamstring, expected back 18 Sep"). The old rule
(≥ 1 flagged and ≥ half of the missed matches *with data*) read that as 1 of 1.

**New rule (replaces the old one; implement exactly):** over the baseline matches in club
order, `injury_run` = the longest run of *consecutive* club matches where he played 0 minutes
**and** his status before that match is 'i' or 's'. A match with no status (`None`), or one he
played in, ends the run. **Badge when `injury_run >= 2`.** The human chose 2 so the rule isn't
too strong: two club matches out in a row is a real absence, while one could be a knock or
noise.
- Row fields: `injury_run` (int) and `back_from_injury` (bool) replace `n_flagged` /
  `n_missed_data`.
- Badge tooltip (macro in `_macros.html`): "missed N club matches in a row while flagged
  injured or suspended".
- Docstring: replace the old badge paragraph with this rule and the Emegha reason, in one or
  two lines.
- Still a marker only: never used for ranking.

## Revision 2 (2026-12-12): per-90 minimum 160 -> 120, chosen by the human
`MIN_MINUTES_PER90` is now **120** (a bit over one full game plus a sub appearance), for both
xGI/90 and xGC/90; tooltips say "120+". Trade-off: more players get a number, a bit noisier.
Above, read "160" as 120 and "159" as 119.

## Files to touch
- `src/real_fpl/web/stats.py` (`risers()`)
- `src/real_fpl/web/queries.py` (`risers_input()`: `g`, `a` instead of `gi`)
- `src/real_fpl/web/templates/risers.html`, `src/real_fpl/web/templates/_macros.html`
  (the injury badge macro only)
- `tests/test_stats.py`, `tests/test_web.py`
- `PLAN.md` (this task's status line only)

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Unit: per-90 rule at 160. A MID with 160 minutes in each period gets xGI/90 values; with 159
      in the window he gets `None` there. Same check for a DEF's xGC/90.
- [ ] Unit: xGI/90 values are right on a hand-computed example (e.g. 1.55 xGI in 198 min → 0.70).
- [ ] Unit: `goals_win` / `assists_win` add up over the window only (baseline goals excluded).
- [ ] Unit, injury badge, each a planted player:
  - Emegha pattern: 1 flagged miss, then 8 misses with status `None`, then a cameo → no badge,
    `injury_run == 1`
  - 2 consecutive flagged misses ('i', then 's') → badge, `injury_run == 2`
  - 2 flagged misses separated by an unflagged miss ('i', 'a', 'i') → no badge
  - 2 flagged misses separated by a match he played → no badge
  - a benched player (misses with status 'a') → no badge
- [ ] `/risers?pos=MID` and `?pos=DEF` render against the real DB (read-only, port 8012, stop it
      after). Report: Emegha's row (badge? xGI/90 cell, G+A cell), and the names of every player
      with the badge in MID and FWD, each with its `injury_run`.
- [ ] Before reporting: `git status` clean, paste `git log --oneline master..HEAD`

## Out of scope
- Ranking formulas, Role/Rate split, κ, window size, baseline rules: unchanged
- Snapshot coverage / server fetching (the gap is reported to the human separately)
- xGI/90 for DEF/GKP, other pages
