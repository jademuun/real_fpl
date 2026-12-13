# 012b: Transfer candidates in code (legal single transfers + roll)

Status: todo   ·   Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-13)

## Goal
`uv run real-fpl transfers --free N` lists every legal single transfer for the tracked team,
ranked by how much it raises the team's best possible XI over the next 3 gameweeks, plus a
"roll" row. This is the search half of the LLM transfer advice: 012c hands the top rows to the
LLM, which only chooses and explains. No LLM in this task.

## Context
**Chain:** 012 `ask-llm` (done) → 012a `entry_transfers` (done) → **012b this** → 012c factors +
prompt → 012d button. Code does the search because the rules are exact arithmetic.

**Decided with Erik (2026-12-13), don't revisit:**
- Free transfers are **typed by the user**: `--free N`, default 1, 0–5. Not computed.
- Budget uses **exact selling prices** from `entry_transfers` (contract in `docs/contracts.md`).
- Gain = **best legal XI** with vs without the transfer, summed over the 3 gameweeks, **no
  captain**. Single transfers only; pairs later.

**Data checked on the laptop DB, 2026-12-13:** `entry_transfers` has 27 rows, all mapped. Per
gameweek it matches `entry_gw.event_transfers`, except the wildcard gameweek (GW6: FPL's
history says 0, we stored 17, because FPL doesn't count wildcard moves). That's expected; it
also shows a player can be bought more than once in a season, so "latest transfer in" matters.

## Definitions (implement exactly; put them in the docstrings)

**Current squad.** Start from `entry_picks` at the latest gameweek G with picks. If
`entry_gw.active_chip` at G is `'freehit'`, use G−1 instead (the squad reverts after a free
hit). Then apply every transfer in `entry_transfers` with `event > G` (made since that deadline;
transfers are visible before the deadline, picks aren't). Skip transfers in free hit gameweeks.

**Bank.** `entry_gw.bank` at G (at G−1 in the free hit case), plus Σ(`element_out_cost` −
`element_in_cost`) over the transfers applied above. Tenths of a million throughout; convert
only for display.

**Current price** of a player: `now_cost` from **his own** latest row in `player_snapshots`
for the season (not the season's global latest snapshot, which may lack him).
**Start price:** `now_cost − cost_change_start` from that same row.

**Purchase price** of a squad player: `element_in_cost` of his latest transfer in (by `time`),
skipping free hit gameweeks; if there's none, he was in the GW1 squad, so his start price.
**Selling price:** paid + ⌊(now − paid) / 2⌋ if now > paid, else now.

**Predictions.** The live predictions as the UI picks them (`queries.live_predictions`: newest
`model_version`, its highest `decision_gw` D). Points per player per gameweek from
`predictions_gw` for gameweeks D, D+1, D+2 (a blank gameweek is 0, a double is the sum). A player
with no prediction row counts as 0 in that gameweek; print how many squad players that hit.

**Best XI** for one gameweek, given 15 players and their points: exactly 1 GKP, and 10
outfielders with DEF 3–5, MID 2–5, FWD 1–3. Exact method: for each legal (d, m, f) with
d + m + f = 10, take the top d DEF, top m MID, top f FWD plus the top GKP; keep the best sum.
**Team value over the window** V(squad) = Σ over the 3 gameweeks of the best XI that gameweek
(the XI may differ each week, as it would in real FPL).

**Candidates.** For every squad player OUT and every player IN with the same position:
IN not already in the squad; `price(IN) ≤ bank + sell(OUT)`; after the swap no club has more
than 3 players (club from `season_players.fpl_team_id` for the current season). For each:
`gain = V(new squad) − V(current squad)` (per gameweek too), `hit = 4 if free == 0 else 0`,
`net = gain − hit`, `bank_after`. Players flagged unavailable are already handled by the
model's predictions (`_avail` versions); don't add a rule.

**Roll.** One row: gain 0, hit 0, and "free transfers next week: min(5, free + 1)". Whether
rolling beats a small gain is the LLM's judgement in 012c, not a rule here.

## Shape
- Pure logic in `src/real_fpl/transform/transfers.py`: `selling_price`, `purchase_prices`,
  `current_squad` (from plain lists/dicts), `best_xi`, `squad_value`, `candidates`. No DB, no
  network. Plain dataclasses or dicts that 012c can turn into JSON.
- `src/real_fpl/transfers.py`: opens the DB **read-only** (as `llm.top_predictions` does),
  loads the inputs above, calls the pure functions.
- `src/real_fpl/cli.py`: `real-fpl transfers [--free N] [--top 20]`. Prints the current squad
  (position, name, club, now / paid / sell price, points per gameweek, in best XI or not), bank,
  V(current), then the top candidates by `net` (out → in, prices, bank after, gain per gameweek
  and total, hit, net) and the roll row. Names and clubs as the UI shows them.
- Comments explain why (Erik is learning): why best XI and not player-vs-player, why selling
  price differs from current price, why the free hit squad is skipped.

## Files to touch
- `src/real_fpl/transform/transfers.py` (new), `src/real_fpl/transfers.py` (new)
- `src/real_fpl/cli.py`
- `tests/test_transfers.py` (new; small made-up squads, no DB file needed for the pure parts)
- `PLAN.md` (this task's status line only)

## Acceptance checks
- [ ] `uv run pytest -q` passes, no network
- [ ] Tests: selling price (rise of 0.1, 0.3, a fall, no change); purchase price uses the latest
      transfer in and skips a free hit; current squad applies a pending transfer and reverts a
      free hit; best XI respects formation limits (e.g. 6 great DEF still gives at most 5); a
      transfer that breaks the 3-per-club rule or the budget is excluded; a bench-only upgrade
      has gain 0; `free=0` gives a −4 hit
- [ ] On the laptop, after `scripts/refresh-predict.sh`: `uv run real-fpl transfers --free 1`
      prints 15 squad players, a bank equal to FPL's shown bank, and a ranked list + roll row
- [ ] Erik compares the printed selling prices with the FPL app's transfers page (it shows each
      player's selling price); they match, or the PR explains why not

## Out of scope
- The LLM, prompts, factors (012c); the UI (012d)
- Pairs of transfers, chips, captain
- Writing to the database
