# 012c: Advice factors in code (bench cover, fixtures, price urgency, ...)

Status: todo   ·   Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-14)

## Goal
Compute, per squad player and per transfer candidate, the factors the LLM will weigh in 012d,
and add **bench cover** to the team value that ranks transfers. Everything is shown in
`real-fpl transfers` so Erik can sanity-check the numbers before any LLM sees them. No LLM here.

## Context
**Chain:** 012 `ask-llm` → 012a `entry_transfers` → 012b `transfers` (done) → **012c this** →
012d modes (differential / safe / fixtures / balanced) + shortlist per mode + `advice.yaml` +
Gemini → 012e button.

**Principle (debrief 2026-12-14): don't count anything twice.** `pred_points` already includes
opponent strength, home/away, recent form, minutes and the injury flag. The factors here are
what the model can't see (fixtures beyond 3 GWs, price moves, risk) or what the modes need.
Code computes every number; the LLM in 012d only weighs them.

## Definitions (implement exactly; formulas in docstrings)

**1. P(plays)** for player i in gameweek g, from the **same** model version
`two_part_v1_avail` at the live `decision_gw`: `P = pred_points / pred_points_if_plays` from
`predictions_gw`, clipped to [0, 1]. This equals P(minutes > 0) × FPL's flag factor (see
`model/train.py` `fit_played`, `model/availability.py` `factor`). Never divide numbers from two
different model versions (`docs/contracts.md`). Missing row or `pred_points_if_plays` ≤ 0 →
P = 1 (no cover), and count those players in the output. In a double gameweek the ratio is the
fixture-weighted average P; accept that approximation.
Why P(minutes > 0) is the right P: FPL auto-subs a starter only if he plays 0 minutes.

**2. Bench cover by scenarios, added to the team value** (decided with Erik 2026-12-14, instead
of a first-order sum that lets one bench player "cover" several starters). For each gameweek g:
- Keep the best XI exactly as 012b picks it (by `pred_points`); the other 4 are the bench,
  sorted by `pred_points`, best first (we assume the manager orders the bench sensibly; FPL
  itself follows the order the manager sets).
- **Risky starters** R = starters with P < 0.98 (constant `RISK_P`). Starters above it are
  treated as certain: this keeps the scenario count small (2^|R|, typically 4–16), and the
  ~4 % baseline risk every player carries mostly cancels between squads anyway.
- For every subset A ⊆ R ("these starters play 0 minutes"), with probability
  `prob(A) = Π_{s∈A} (1 − P_s) × Π_{s∈R∖A} P_s` (independence assumed):
  fill the gaps the way FPL auto-subs do: go through the missing starters, and for each take the
  first bench player (best first) not already used who keeps the XI legal (GKP only for GKP;
  DEF 3–5, MID 2–5, FWD 1–3 after the swap). Process the missing GKP first, then outfielders in
  XI order. A gap with no legal bench player stays empty.
  `gain_A = Σ pred_points of the bench players who came in`.
- `cover_g = Σ_A prob(A) × gain_A`, and `V(squad) = Σ_g (best_xi_g + cover_g)`; transfer `gain`
  uses this V.
- Why it's right to use a bench player's `pred_points` (which already includes his own P): if he
  doesn't play either, FPL moves to the next bench player; we ignore that second step (small).
- If |R| > 10, keep the 10 lowest-P starters in R and treat the rest as certain (guard against
  2^15 scenarios on odd data); say so in the output.
- Performance: cache the squad's scenario result per gameweek; a candidate only changes one
  player, so recompute only when the swap touches the XI or the bench. Target: the full
  `transfers` run stays under ~3 s on the laptop.

Why P is the right probability here (checked with Erik on real data, 2026-12-14): P is the
chance of **any** minutes. Partial minutes live in S, not in P: Eze featured in 12 of 15
(4 times 60+, 38 % of minutes) and has P 0.92, S 3.30. So a regular substitute gets little
cover (1 − 0.92), exactly matching FPL, which auto-subs only at 0 minutes. A flagged player's
P is multiplied by FPL's chance, so he gets large cover, as he should.
Refactor while here: `best_xi` returns the chosen players as well as the sum, and the "In XI"
display uses that (removes the duplicate search `_xi_members`, reviewer note on 012b).

**3. Fixture outlook** for a player's club, gameweeks D+3 … D+7 (D = live `decision_gw`), weights
0.6, 0.45, 0.3, 0.2, 0.1:
`outlook = Σ_k w_k × Σ over the club's fixtures in GW D+k of ease`, `ease = (5 − FDR) / 3`
(FDR 2 → 1.0, FDR 5 → 0.0), FDR = `team_h_difficulty` for the home side, `team_a_difficulty`
for the away side, from `fixtures`. A blank adds 0, a double adds two terms. Weights and
horizon as constants at the top of the module. **Temporary:** FPL's FDR is crude; replace with
our own schedule-adjusted strength after task 005 (note in a comment and in PLAN.md).

**4. Price signals** from each player's own latest `player_snapshots` row:
`cost_change_event`, `net_transfers = transfers_in_event − transfers_out_event`,
`selected_by_percent`. Trend: `up` if his `net_transfers` is in the top 5 % of all players in
that snapshot, `down` if in the bottom 5 %, else `flat` (rank-based so no absolute threshold).
- **Buy urgency** (candidate IN): `trend == up` and `bank_after < 1` (tenths), i.e. one £0.1m
  rise makes this move unaffordable.
- **Sell urgency** (squad player / candidate OUT): `trend == down` and
  `selling_price(paid, now − 1) < selling_price(paid, now)`, i.e. one more drop costs money
  (because of the half-rise rule a drop sometimes costs nothing).

**5. Ownership:** `selected_by_percent` (above).

**6. Riser score** (for differential mode): reuse `queries.risers_input` + `stats.risers`
(task 011): ΔX for MID/FWD, ΔC for DEF/GKP, κ as the Risers page computes it. NULL when the
player isn't in that output.

**7. Season quality** (for safe mode), this season from `player_gw`: `xgi90` (xGI per 90),
`minutes_share` (his minutes / (his club's finished matches × 90)), `points_per_m`
(total points / current price in £m). If the Stats page already computes any of these, reuse it.

## Output
- `transfers.py` returns, per squad player and per candidate (both OUT and IN side), a dict
  with all factors above; this is what 012d will serialise for the prompt.
- `real-fpl transfers` prints: in the squad table P (per GW), outlook, trend, owned %, sell
  urgency; per candidate the IN player's P, outlook (IN vs OUT), trend, owned %, riser score,
  buy/sell urgency flags, and the gain now including bench cover. Keep lines readable; a
  `--wide` flag may show the rest.
- Print how many squad players had no `two_part_v1_avail` row (P defaulted to 1).

## Files to touch
- `src/real_fpl/transform/transfers.py` (P, scenario cover, best_xi members, outlook, trend,
  urgency: pure)
- `src/real_fpl/transfers.py` (load two_part rows, fixtures, snapshots, riser + season inputs)
- `src/real_fpl/cli.py` (`transfers` output)
- `tests/test_transfers.py`
- `PLAN.md` (this task's status line only)

## Acceptance checks
- [ ] `uv run pytest -q` passes, no network
- [ ] Tests: P from the ratio, clipping, missing → 1; cover is 0 when every starter has P ≥ 0.98;
      one risky starter with P = 0.5 gives cover = 0.5 × the best legal bench player;
      **two risky DEF with one bench DEF: the bench DEF is used once** (scenario 'both miss' fills
      one gap only), so cover < the first-order sum; scenario probabilities sum to 1;
      a GKP is covered only by the bench GKP; cover respects formation (a DEF can't be replaced
      by a MID if that leaves 2 DEF); the |R| > 10 guard; outlook with a blank and a double; ease mapping; trend by
      rank; buy urgency only when trending up and bank_after = 0; sell urgency true for a drop
      that changes the selling price and false for one that doesn't
- [ ] Live on the laptop: `real-fpl transfers --free 1` shows the new columns; bench cover
      changes some gains vs 012b (report the top 10 before/after); no P outside [0, 1];
      report each squad gameweek's |R|, cover, and the run time
- [ ] Spot-check by hand (report it): one squad player's P vs his two_part numbers; one club's
      outlook from `fixtures`

## Out of scope
- Modes, shortlist per mode, `advice.yaml`, the LLM (012d); UI (012e)
- Price prediction; news; our own fixture strength (after 005)
- Writing to the database
