# 011: Risers v2: 3-match window, ranked by expected output per club match

Status: todo   ·   Area: ui   ·   Model tier: sonnet (planned with the main agent 2026-12-12)

## Goal
The Risers page reacted too late, and its ranking (Δ points per club match) rewarded lucky
games. Use a 3-match window and rank each position on the *expected* output that earns it FPL
points, so a role change shows up sooner and luck counts less. Decided with the human.

## Already on this branch (keep)
`WINDOW = 3` in `risers()` (`src/real_fpl/web/stats.py`), page text "last 3 club matches",
tests adjusted. Baseline stays **all earlier club matches this season** (`ms[:-WINDOW]`).

## Definitions (implement exactly; put the formulas in the docstring)
For one player and a set M of his club's matches (window W = last 3, baseline B = the rest),
for each club match j ∈ M: m_j his minutes (0 if he missed it), x_j his xGI, g_j his goals +
assists, λ_j his `expected_goals_conceded` (opponent xG while he was on the pitch; 0 if he
didn't play). A missed match is in M with zeros: it counts against him.

- **MID / FWD score**: X(M) = Σ x_j / |M|, expected goal involvements per club match.
  Rank by **ΔX = X(W) − X(B)**. (X = minutes share × xGI/90, so it captures both "plays more"
  and "does more when he plays", with no minimum-minutes rule needed.)
- **DEF / GKP score**: expected clean-sheet points per club match,
  C(M) = κ · 4 · Σ 𝟙{m_j ≥ 60} · e^(−λ_j) / |M|. Rank by **ΔC = C(W) − C(B)**.
  - e^(−λ) = P(0 goals) under Poisson(λ); its conditional mean removes finishing luck, so
    it's much less noisy than actual clean sheets (in 2025-26 data, SD per match 0.81 vs 1.79).
  - **κ calibrates it to real clean sheets**: e^(−λ) runs high (2025-26 DEF full matches: mean
    e^(−λ) 0.321 vs actual clean-sheet rate 0.276). κ = (clean sheets) / Σ e^(−λ_j) over all
    DEF+GKP player-matches with m_j ≥ 60 in the **current season so far**, computed in the
    query and passed in. κ = 1 if there are none. Show κ in a page footnote.
- **ΔGI** = Σ g_j / |M| difference: shown as a column, **never used for ranking**. It's the
  outcome, and mostly luck over 3 matches; it confirms what xGI suggests.

## Page
- Position selector (`?pos=MID` etc., FWD / MID / DEF / GKP; default MID). Rank within it.
- Columns, all positions: player, team, price, price change, net transfers (as now),
  **the ranking score's window value and Δ**, Δ minutes share (before → after), Δ xGI/90
  (per-90 columns keep the 180-min rule; "–" otherwise), ΔGI per club match,
  **next 3 fixtures**: opponent short name, H/A and FPL difficulty 1–5, reusing the existing
  helper/macro the player and Best fixtures pages use (`queries.py` ~l.283–440; don't add a
  second difficulty measure).
- DEF / GKP add: xGC/90 baseline → window and actual clean sheets in the window.
- One-line explanation above the table per position (what the score is, in plain words).
- Keep `w_min == 0` → excluded, `MIN_BASELINE_MATCHES = 4`, read-only DB, top 40.

## Files to touch
- `src/real_fpl/web/stats.py` (`risers()`, pure), `src/real_fpl/web/queries.py`
  (`risers_input()`: add goals, assists, xGC per match, κ, next fixtures)
- `src/real_fpl/web/app.py` (route param `pos`), `src/real_fpl/web/templates/risers.html`
- `tests/test_stats.py`, `tests/test_web.py`
- `PLAN.md` (this task's status line only)

## Acceptance checks
- [ ] `uv run pytest -q` passes
- [ ] Unit: the human's example. MID A goes 0 → 100% minutes with xGI/90 0 → 0.05; MID B
      goes 10% → 85% with 0.02 → 0.6. B ranks above A.
- [ ] Unit: a DEF with unchanged λ who keeps two lucky clean sheets in the window gets ΔC = 0
      (ranking ignores actual clean sheets); a DEF going bench → starter ranks first
- [ ] Unit: C uses only matches with m_j ≥ 60; κ scales C; κ = 1 when no data
- [ ] `/risers?pos=MID` and `?pos=DEF` render against the real DB (read-only, port 8012, stop
      it after) and with no DB ("data refreshing"). Report κ and the top 5 for MID and DEF.
- [ ] Before reporting: `git status` clean, paste `git log --oneline master..HEAD`

## Out of scope
- Defensive-contribution points, a combined expected-points score, model features
- Changing other pages or the fixture-difficulty source

## Revision 2 (2026-12-12, agreed with the human after seeing v2) — supersedes "Page" columns above

**Role / rate split** (replaces the Δ xGI/90 column; always sums exactly to Δ):
- MID/FWD, with s = minutes / (90·|M|) and r = xGI per 90:
  Role = (s_W − s_B)·r_B, Rate = s_W·(r_W − r_B). If s_B = 0 (no baseline minutes), set
  r_B := r_W, so it is all Role.
- DEF/GKP, with s60 = share of club matches with m ≥ 60 and p = mean e^(−λ) over those matches:
  Role = 4κ·(s60_W − s60_B)·p_B, Defence = 4κ·s60_W·(p_W − p_B). If s60_B = 0, set
  p_B := p_W (all Role); if s60_W = 0, set p_W := p_B (Defence 0).
- Unit test: Role + Rate (and Role + Defence) == Δ to 1e-9 on random inputs; the bench→starter
  case is mostly Role; same-minutes-better-output is all Rate.

**Columns** (short headers, each with a `title` tooltip giving meaning and formula):
- MID/FWD (11): Player (+ badge) · Team · £ "5.6 ▲0.1" (price + `cost_change_event`) · Net
  ("+26k") · xGI/m "before→now" · Δ · Role · Rate · Mins "22→73%" · G+A (actual count, last
  3) · Next 3 (`fixture_chips` compact/mini mode).
- DEF/GKP (13): Player (+ badge) · Team · £ · Net · xCS/m "before→now" · Δ · Role · Defence ·
  Mins · xGC/90 "before→now" (keeps the 180-min rule, "–" below) · CS (last 3) · G+A (last 3)
  · Next 3.
- Dropped: Δ xGI/90, Δ pts/90, separate price-change column, Δ GI/match.
- Goal: the table fits without horizontal scroll at ~1280 px width.

**Injury badge** (marker only, never affects ranking): next to the name, "⟲ back from injury"
with tooltip "flagged in N of M missed matches". For each baseline match he missed (m_j = 0),
take FPL's status from the newest snapshot taken before that gameweek's deadline — the same
rule as `model/availability.py` (`snapshot.gameweek = match gameweek − 1`; read it, don't
import model code into web). Flagged = status 'i' or 's'. Badge if he was flagged for ≥ 1 and
for at least half of the missed baseline matches that have snapshot data. Snapshots start Sept
2026; matches without data don't count either way. A small macro in `_macros.html`. Unit test
with a planted injured player (badge) and a benched one (no badge).

## Revision 3 (2026-12-12, agreed with the human) — midpoint split, supersedes Revision 2's formulas
Rev 2 valued Role at the baseline rate. On real data that let a thin baseline decide the story
(Ngumoha 22→73% minutes came out Role +0.11 / Rate +0.65 because his baseline rate came from
sub cameos; Harwood-Bellis bench→starter came out Role +0.06 because his one 60+ baseline
match conceded 3.55 xG). Use the symmetric (midpoint) split, which shares the cross term
Δs·Δr equally and still sums exactly to Δ:
- MID/FWD: Role = (s_W − s_B)·(r_B + r_W)/2, Rate = (r_W − r_B)·(s_B + s_W)/2.
  If s_B = 0, r_B := r_W (so Rate = 0, all Role).
- DEF/GKP: Role = 4κ·(s60_W − s60_B)·(p_B + p_W)/2, Defence = 4κ·(p_W − p_B)·(s60_B + s60_W)/2.
  If s60_B = 0, p_B := p_W; if s60_W = 0, p_W := p_B.
- Docstring: state the formula, that it's the midpoint (Shapley) split, and why (above).
- Tests: keep Role + Rate == Δ on random inputs; add a symmetry test (swapping window and
  baseline flips the sign of both terms); update expected values in existing tests.
Injury badge rule unchanged.
