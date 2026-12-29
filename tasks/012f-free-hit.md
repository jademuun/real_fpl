# 012f: Free hit team (main + differential), compared with the current squad

Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-28)

## Goal
`uv run real-fpl free-hit` shows, for each gameweek of the window (D, D+1, D+2), how many
predicted points a free hit would add over the current squad, plus two free hit teams per
gameweek: the **main** team (most predicted points) and a **differential** team (at most N
highly owned starters), with what the differential costs in points. It tells Erik **when**
playing the free hit is worth most. Pure code, read-only, no LLM.

## Context
**Chain:** 012 `ask-llm` → 012a → 012b `transfers` → 012c factors (all done) → **012f this** →
012d advice modes (Gemini) → 012e button. 012d will later read this task's per-gameweek gain as
one more factor ("free hit worth +14 in GW D+1, best transfer +3: save it"). Nothing for 012d
is built here, but keep the result a plain dict (`load_and_solve`) so 012d can call it.

**Decided with Erik (2026-12-28), don't revisit:**
- Code builds the team, not Gemini: it is an exact optimisation, solved by **integer linear
  programming** (`scipy.optimize.milp`; add `scipy` as a direct dependency, it is already in
  `uv.lock` through another package; never hand-edit `uv.lock`, run `uv add scipy`).
- One gameweek at a time (a free hit lasts one gameweek, then the squad reverts), for each of
  D, D+1, D+2 (D = live `decision_gw`; predictions reach no further).
- Exactly two teams per gameweek: **main** and **differential**. The differential uses a
  **hard cap** on highly owned starters, not an ownership penalty in the objective (a cap is
  easy to read; a penalty weight is not).
- The cap numbers and the bench weights live in a settings file, not in code.
- **Revised 2026-12-29 after the first build (Erik):** the bench is "one real sub + enablers":
  slot weights 0.2 (first outfield sub) / 0.1 (the other two outfield bench players) / 0.05
  (bench keeper), replacing the single `bench_weight` 0.1. The differential is **> 10 %, at most
  3 starters** (20 %/4 barely changed the team: only 17 players are above 20 %). Why these
  weights: in the free hit XIs P(at least one outfield starter misses) was 44–55 %, P(at least
  two) 10–17 %, so the first sub matters and the rest are mostly money savers. Tried in a
  scratch run: GW18 bench Delap 5.3 + O'Nien 3.9, Egan 3.9, Rushworth 4.4; differential costs
  1.5 / 2.0 / 1.4 in GW18–20.
- **Final, 2026-12-29 (Erik, after seeing the page):** at most **4** starters above 10 %
  (15 % was too close to the main team; 10 %/4 costs 0.5 / 1.2 / 0.7 in GW18–20).

**Data checked on the laptop DB, 2026-12-28:** live `decision_gw` = 18, so the window is
GW18–20. `entry_gw.active_chip` this season: GW1 bboost, GW6 wildcard, GW7 3xc, no free hit.

## Definitions (implement exactly; put the formulas in docstrings)

**Shared loading, refactor first.** `transfers._run` loads squad, bank, selling prices,
player info, points and P(plays) inline. Move that part, unchanged, into
`transfers.load_squad(conn, now) -> dict` (keys at least: `season, pred, d, entry, pick_gw,
freehit_gws, squad, bank, info, points, p_play, price, sell, positions, clubs, no_p`) and have
`_run` call it. `transfers` output must not change (acceptance check below).

**Pool.** Every player in `points` and `info` whose position is in `t.POSITIONS` and whose
`club_id` is not None (012b's buy pool plus the club filter, deliberate: the club constraint
needs a club), **plus every current squad player** (pts 0 where `points` has no row; a squad
player with no club is left out of the club constraint). Why: then the current 15 is always a
feasible free hit, which the acceptance check relies on.

**Cost of a player in a free hit**, tenths: `sell[p]` if p is in the current squad (keeping
him is not a sale), else `now_cost`. **Budget** = `bank + Σ sell[p]` over the 15 squad players.
Why: FPL's free hit budget is your squad's selling value plus bank, and the squad reverts
afterwards, so no money is lost or gained.

**ILP for gameweek g** (pure function in `transform/freehit.py`; pts_i = `points[i][g]`,
the summed `pred_points` of that gameweek, 0 in a blank, two fixtures in a double).
Binary variables per pool player: `x_i` (in the 15), `s_i` (starts), `c_i` (captain),
`f_i` (the first outfield sub).
- Squad: Σx = 2 GKP, 5 DEF, 5 MID, 3 FWD. Club: Σx ≤ 3 per club (`t.MAX_PER_CLUB`).
  Budget: Σ cost_i x_i ≤ budget.
- XI: s_i ≤ x_i; Σs = 11; starters: GKP = 1, DEF 3–5, MID 2–5, FWD 1–3 (`t.LIMITS`).
- Captain: c_i ≤ s_i; Σc = 1.
- First sub: f_i ≤ x_i − s_i (on the bench); f_i = 0 for GKP; Σf = 1.
- Objective (maximise): Σ pts_i s_i + Σ pts_i c_i + Σ w_i pts_i (x_i − s_i − f_i)
  + **w_first** Σ pts_i f_i, where w_i = **w_gk** for a GKP and **w_other** for an outfielder.
  Settings `bench.first_sub` 0.2, `bench.other_outfield` 0.1, `bench.gk` 0.05. Why: real
  bench cover (012c) is not linear, so the solver gets a linear stand-in: the first outfield
  sub comes on about half the time, the others rarely, so the first is worth paying for and
  the rest are enablers. The **reported** value never uses these weights (see below).
  The solver's f_i is not shown; the printed bench order is gw_value's (best first).
- Differential = same ILP plus Σ s_i over {i : owned_i > `owned_above`} ≤ `max_starters`
  (settings 10.0 % and 4). owned = `selected_by_percent` from his own latest snapshot;
  None counts as above the threshold (a differential must not rest on a missing number).
  **Also x_i ≤ s_i for every high-owned i**: a high-owned player may be in the 15 only as a
  starter. Why: the printed XI is gw_value's (by pts, blind to ownership); without this a
  high-owned bench player with more pts would move into the printed XI, break the cap and make
  `diff_cost` look smaller than it is. With it, gw_value can only drop high-owned starters.
- Infeasible (can't happen with real data, but tests may build it) → that team is None, and
  the output says so; never crash.
- Ties: the solver may return any optimum; tests compare objective values, not player ids.

**Reported value of any 15 in gameweek g** (the same for the current squad and both free hit
teams, so the numbers compare): `value = gw_value(...)["value"] + captain`, where gw_value is
012c's best XI + bench cover with P(plays), and captain = the highest pts among that XI.
Why the captain is added here although `transfers` leaves it out: on a free hit the captain is
part of what you buy; adding it to both sides keeps the comparison fair. Note it in the output
header.
- `gain_main = value(main) − value(current)`; `gain_diff = value(diff) − value(current)`;
  `diff_cost = value(main) − value(diff)`.
- The XI and bench of the printed team are the ones gw_value picks (not the solver's s_i),
  so the printout matches the value. If they differ from the solver's XI, that is fine.

**Chip note.** From `entry_gw.active_chip`: list the gameweeks this season where `freehit`
was played. Assume FPL's 2025-26 rule (one set of chips per half; first half ends at the GW19
deadline): constant `FIRST_HALF_LAST_GW = 19` with a comment that this is assumed and should be
checked against bootstrap `chips[].stop_event` later. For each window gameweek print
"free hit available" or "free hit already used this half". Information only: the search runs
regardless.

**Settings.** New file `config/advice.yaml` (012d will add its modes to it):
```yaml
free_hit:
  bench:                  # solver only; the reported value uses real bench cover
    first_sub: 0.2        # the best outfield bench player (the one who really covers)
    other_outfield: 0.1   # the other two outfield bench players (enablers)
    gk: 0.05              # the bench keeper
  differential:
    owned_above: 10.0     # selected_by_percent
    max_starters: 4       # of the XI
```
Load it with a `load_advice()` in `config.py` next to `load_config` (same pattern).

**CLI** `uv run real-fpl free-hit [--gw N]`:
1. Header: model version, decision GW, budget (m), "values = best XI + captain + bench cover".
2. One line per window gameweek: `GW | current | main (gain) | differential (gain) | diff
   costs | chip note`.
3. Both teams in full for one gameweek: `--gw N` (must be in the window, else exit 1 with a
   message), default the gameweek with the largest `gain_main`. Per player: position, name,
   club, price (cost as defined above), pts, owned %, "(C)" for the captain, "in squad" if he is
   in the current squad, bench marked. Plain `console.print` lines like `transfers` (no rich
   Table), `markup=False`.
4. Elapsed time. Target: under ~3 s on the laptop (6 small ILPs + gw_value calls).
Errors: `NoData` and "data refreshing" exactly as `transfers` handles them.

## Files to touch
- `src/real_fpl/transfers.py` (extract `load_squad`, no behaviour change)
- `src/real_fpl/freehit.py` (new: read-only loader + `load_and_solve(gw=None, dsn=None, now=None)`)
- `src/real_fpl/transform/freehit.py` (new: pure ILP + value + chip note, no DB)
- `src/real_fpl/config.py` (`load_advice`)
- `config/advice.yaml` (new)
- `src/real_fpl/cli.py` (`free-hit` command)
- `pyproject.toml`, `uv.lock` (via `uv add scipy` only)
- `tests/test_freehit.py` (new)

## Acceptance checks
- [ ] `uv run pytest -q` passes.
- [ ] Unit tests on a small synthetic pool (no DB), checked against brute force where feasible:
  - squad shape 2/5/5/3, ≤ 3 per club, cost ≤ budget, exactly one captain among the XI;
  - a current-squad player costs his `sell`, not `now_cost` (build a case where only that
    makes the best team affordable);
  - the differential respects the cap **on the printed (gw_value) XI**, not only on the
    solver's s_i, including a case with a cheap high-owned keeper who outscores the
    differential keeper; a None ownership counts as above the threshold;
  - with the cap set to 11, differential **solver objective** = main solver objective (not
    `value()`: tied optima can differ in bench cover);
  - an infeasible budget returns None, no exception;
  - `value()` of a 15 = gw_value value + the XI's best pts.
- [ ] `uv run real-fpl transfers` output is identical before and after the refactor (diff of
  the two runs on the laptop DB, ignoring the "computed in" line).
- [ ] Unit test and live run: for every window gameweek the main team's **solver objective** ≥
  the same solver run on a pool of only the current 15 (the optimum of the same objective
  over those 15: XI, captain and first sub chosen by the solver), within 1e-6. Provable, because the current 15 is in the pool and fits the budget. The reported
  `gain_main` (with real bench cover) is information only and may be slightly negative.
- [ ] `uv run real-fpl free-hit` runs on the laptop DB in < ~3 s.
- [ ] `uv run real-fpl free-hit --gw 99` exits 1 with a clear message.
- [ ] The database is opened read-only (`db.connect(readonly=True)`); nothing is written.

## Out of scope
- Any Gemini call or prompt (012d), any UI page or button (012e).
- Wildcard or multi-gameweek plans; bench boost / triple captain interplay.
- Reading FPL's chip windows from the API (constant for now).
- Changing how `transfers` values a squad (it stays without captain).
