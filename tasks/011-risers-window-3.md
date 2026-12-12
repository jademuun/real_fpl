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
