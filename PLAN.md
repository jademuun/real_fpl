# Plan

The short index of work. Each line points to a self-contained spec in `tasks/`. The planner
(main session) edits this file; implementers update only their own task's status line.
How the workflow runs: `docs/operations.md`.

## Now
| # | Task | Area | Status |
|---|---|---|---|
| 001 | [Risers page](tasks/001-risers.md) | ui | todo |
| 003 | [Two-part model](tasks/003-two-part-model.md) | model | review |
| 011 | [Risers v2: 3-match window, expected output](tasks/011-risers-window-3.md) | ui | done |
| 011a | [Risers polish: xGI/90, G+A split, injury badge](tasks/011a-risers-polish.md) | ui | review |
| 013 | [SQLite → Postgres](tasks/013-postgres.md) | all | todo |
| 013a | [Nightly backup on the server](tasks/013a-nightly-backup.md) | ingest | todo (after 013) |

001 and 003 can run in parallel: their "Files to touch" don't overlap (web/ vs model/).

**013 runs alone** (decided 2026-12-15): it touches nearly every module, so no other code task,
003a and 006 included, starts until it's merged.

## Next
| # | Task | Area | Status |
|---|---|---|---|
| 006 | [Live gameweek + fixture lag](tasks/006-live-deadline.md) | ingest | todo |
| 004 | [DEF bias + last-season features](tasks/004-def-bias-last-season.md) | model | todo |
| 002 | [Targets for best-fixture clubs](tasks/002-fixture-targets.md) | ui | todo |
| 005 | [Schedule-adjusted strength](tasks/005-schedule-adjusted-strength.md) | model | todo |
| 007 | [Set-piece takers](tasks/007-set-piece-takers.md) | model | todo |
| 008 | [Position-aware defensive contribution](tasks/008-defensive-contribution.md) | model | todo |
| 009 | [Injury news return dates](tasks/009-injury-news-dates.md) | model | todo |
| 010 | [Points if he plays](tasks/010-points-if-plays.md) | model + ui | in review |
| 012 | [Hello Gemini: first LLM API call](tasks/012-llm-hello.md) | ingest | done |
| 012a | [Fetch team transfers (purchase prices)](tasks/012a-entry-transfers.md) | ingest | done |
| 012b | [Transfer candidates in code](tasks/012b-transfer-candidates.md) | model | done |
| 012c | [Advice factors in code](tasks/012c-advice-factors.md) | model | review |

Serial chains (shared files, never in parallel): 003 → 004 → 005 → 007 → 008 all touch
`features/model_rows.py` or `model/train.py`; 001 → 002 share `web/stats.py`.
010 touches `model/train.py` and `web/queries.py`: not in parallel with 004 or 002.

## Later (no spec yet)
- Risers DEF/GKP: "expected defensive points" per club match instead of clean sheets only
  (after 011): + appearance points (2 for 60+), + clean sheets, − 1 per 2 goals conceded
  (E[⌊N/2⌋], N ~ Poisson(λ)). Both sides needed: the deduction alone makes starting look
  worse than the bench. Discuss first: defensive contribution? appearance points for MID/FWD?
- Three-part model (0 / 1–59 / 60+ minutes), after 003: FPL pays 1 vs 2 appearance points
  and clean sheets only from 60 min, so "plays" isn't one outcome.
- Make the two-part model the UI default: decided against for now (ties with trees on
  2026-27); revisit later in the season.
- LLM transfer advice, after 012c (debrief 2026-12-14). Code computes, the LLM weighs:
  012d modes (differential / safe / fixtures / balanced): shortlist per mode = top ~8 by gain +
  the best mode-specific candidates that pass budget and club rules; merge ties (same IN, same
  gain); `config/advice.yaml` holds each mode's instructions in Erik's words; Gemini picks or
  rolls, code validates the JSON. 012e "optimise" button in the UI.
- **Check P(plays) calibration** (found in 012c, 2026-12-14): `two_part_v1_avail`'s P looks too
  low for regular starters (Erik's squad: Vuskovic featured 15/15 → P 0.84, Calafiori 14/15 → 0.66,
  no flags; implied ~1.2 starters missing per GW vs ~0.35 actual). Read `train`'s calibration table
  for P over all players, by P bin and for high-minutes players; if it's off, fix P in the model
  (features, calibration step). Affects 012c's bench cover (likely ~3× too big) and the two-part
  predictions themselves (P × S would underrate nailed starters).
- After 005: replace FPL's FDR in 012c's fixture outlook with our schedule-adjusted strength.
- News for the advice (press conferences, injuries): find a source that passes the data-source
  rules first; Gemini's own Google Search grounding is the other option. Compare with/without.
- Price-change prediction (data collection is running; needs months of snapshots).
- Server runs `build-features` + `train` after each fetch (keeps a live track record).
- Rest days / `dim_date` (blocked: needs a cup and European fixtures source that passes the
  data-source rules).
- Team at the time of each match (`players` is Type 1; past rows show today's club).
