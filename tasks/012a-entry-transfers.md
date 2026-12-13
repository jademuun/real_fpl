# 012a: Fetch the tracked team's transfer history (purchase prices)

Status: todo   ·   Area: ingest   ·   Model tier: sonnet (planned with the main agent 2026-12-13)

## Goal
Store every transfer the tracked team has made this season, with the price paid and received.
012b needs the **price paid** for each squad player to compute his **selling price**, because
the budget for a transfer is bank + selling price, and with a £0.5m bank a £0.1–0.2m error
decides whether a move is affordable. Decided with Erik: fetch the exact prices before 012b,
instead of approximating.

## Context
**The LLM chain** (code does the search, the LLM the judgement): 012 `ask-llm` (done) → **012a
this** → 012b legal single transfers + best-XI gain over 3 GWs + roll, in code → 012c factors +
prompt, the LLM chooses or rolls → 012d "optimise" button.

**The endpoint**: `GET /entry/{entry_id}/transfers/` on the FPL API. Public, no login, like
`entry_history` / `entry_picks`. Returns a JSON **list**, one object per transfer, the whole
season in one response:
`{"element_in": int, "element_in_cost": int, "element_out": int, "element_out_cost": int,
"entry": int, "event": int, "time": "ISO-8601"}`. Costs in tenths of a million, as everywhere
in FPL. Confirm the shape on the first real response (server) and adjust if a field differs.

**FPL selling price rule (for 012b, recorded here so the contract says what the data is for):**
sell = paid + ⌊(now − paid) / 2⌋ in tenths when now > paid, else now. Free hit transfers are
listed by FPL but the squad reverts the next gameweek, so they never set a purchase price.

**Decisions (don't revisit):**
- New table `entry_transfers`, contract in `docs/contracts.md` (already written in this PR, see
  "Contract: entry"). Implement it exactly as written there.
- Fetched inside `ingest_entry` (`src/real_fpl/sources/fpl.py`), so it runs with
  `fetch-fpl --snapshot` and only when `REAL_FPL_ENTRY_ID` is set. One request per run: the
  response is small and transfers can be added until the next deadline, so always re-fetch.
  Raw-first via `fetcher.get_json(..., label="entry-transfers")`. Upsert on the natural key.
- Parsing is a pure function `entry_transfers_rows(transfers, season, entry_id, mapping)` in
  `src/real_fpl/transform/entry.py`, next to `entry_picks_rows`; same NULL-when-unmapped rule.
- `reparse-entry` also re-stores transfers from the **newest** archived transfers response
  (each response holds the whole season, so the newest one is enough).
- The endpoint goes in `config/sources.yaml` (`entry_transfers`), not in code.
- No purchase/selling-price logic here: that's 012b. This task only stores facts.
- Laptop: never run `fetch-fpl` here. The real fetch happens on the server after merge.

## Files to touch
- `config/sources.yaml` (endpoint)
- `src/real_fpl/db.py` (table, with a comment linking the contract; add it to the tables
  listed by `status` if entry tables are listed there)
- `src/real_fpl/transform/entry.py` (`entry_transfers_rows`)
- `src/real_fpl/sources/fpl.py` (`ingest_entry` fetch + upsert, `reparse_entry`, return count)
- `src/real_fpl/cli.py` (print the transfer count where the entry summary is printed)
- `tests/test_entry.py` (made-up sample with entry id 1, as the existing samples do)
- `PLAN.md` (this task's status line only)

## Acceptance checks
- [ ] `uv run pytest -q` passes, no network
- [ ] Tests: rows parsed from a 3-transfer sample (one with an unmapped element → NULL opta);
      `ingest_entry` with the stand-in fetcher stores them and a second run doesn't duplicate;
      `reparse_entry` restores them from an archived sample
- [ ] `init_db` on a copy of the laptop DB (`cp` it to the scratchpad first) creates the table
      and leaves the other tables untouched
- [ ] After merge, on the server (Erik runs it): `fetch-fpl --snapshot`, then
      `SELECT event, count(*) FROM entry_transfers GROUP BY event` is compared with
      `entry_gw.event_transfers` per gameweek; any difference is explained (e.g. how FPL counts
      wildcard/free hit moves) in the PR, not silently accepted

## Out of scope
- Selling prices, budgets, transfer candidates (012b)
- Any UI change
- Running any fetch on the laptop
