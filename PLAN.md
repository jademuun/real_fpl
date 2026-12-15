# Plan

The short index of work. Each line points to a self-contained spec in `tasks/`. The planner
(main session) edits this file; implementers update only their own task's status line.
How the workflow runs: `docs/operations.md`.

## Now
| # | Task | Area | Status |
|---|---|---|---|
| 015 | [Load 2022-23 and 2023-24](tasks/015-two-older-seasons.md) | ingest | todo (step 0 on the server first) |
| 016 | [Does training on them help? (experiment)](tasks/016-train-on-older-seasons.md) | model | todo (after 015's backfill) |
| 003b | [Better P(plays) from who starts (experiment)](tasks/003b-p-start-features.md) | model | paused (after 016; its spec needs revising first) |

**Order decided 2026-12-16:** more seasons first, then midweek features, never both in one step:
otherwise a better score can't be credited to either. 015 also loads the cup matches of both
seasons, so 003b can use them if 016 says the extra seasons help.

## Done
001, 003, 003a, 004, 006, 008, 010, 011, 011a, 012, 012a, 012b, 012c, 013, 014, 014a (all merged; specs in `tasks/`).

## Next
| # | Task | Area | Status |
|---|---|---|---|
| 002 | [Targets for best-fixture clubs](tasks/002-fixture-targets.md) | ui | todo |
| 005 | [Schedule-adjusted strength](tasks/005-schedule-adjusted-strength.md) | model | todo |
| 007 | [Set-piece takers](tasks/007-set-piece-takers.md) | model | todo |
| 013a | [Nightly backup on the server](tasks/013a-nightly-backup.md) | ingest | parked (2026-12-15; until Erik asks) |
| 009 | [Injury news return dates](tasks/009-injury-news-dates.md) | model | todo |

Serial chains (shared files, never in parallel): 015 → 016 → 003b → 005 → 007 all touch
`features/model_rows.py` or `model/train.py`.

## Later (no spec yet)
- Risers DEF/GKP: "expected defensive points" per club match instead of clean sheets only
  (after 011): + appearance points (2 for 60+), + clean sheets, − 1 per 2 goals conceded
  (E[⌊N/2⌋], N ~ Poisson(λ)). Both sides needed: the deduction alone makes starting look
  worse than the bench. Discuss first: defensive contribution? appearance points for MID/FWD?
- Three-part model (0 / 1–59 / 60+ minutes), after 003: FPL pays 1 vs 2 appearance points
  and clean sheets only from 60 min, so "plays" isn't one outcome.
- Make the two-part model the UI default: decided against for now (ties with trees on
  2026-27); revisit later in the season.
- 004a [last-season features](tasks/004a-last-season-features.md), after 016,
  before August 2027 (it helps mainly in the first weeks of a season). 015 does its backfill.
- LLM transfer advice, after 012c (debrief 2026-12-14). Code computes, the LLM weighs:
  012d modes (differential / safe / fixtures / balanced): shortlist per mode = top ~8 by gain +
  the best mode-specific candidates that pass budget and club rules; merge ties (same IN, same
  gain); `config/advice.yaml` holds each mode's instructions in Erik's words; Gemini picks or
  rolls, code validates the JSON. 012e "optimise" button in the UI.
- After 003b, if it ships: re-check 012c's bench cover. Before 012d.
- After 005: replace FPL's FDR in 012c's fixture outlook with our schedule-adjusted strength.
- News for the advice (press conferences, injuries): find a source that passes the data-source
  rules first; Gemini's own Google Search grounding is the other option. Compare with/without.
- Price-change prediction (data collection is running; needs months of snapshots).
- Server runs `build-features` + `train` after each fetch (keeps a live track record).
- `dim_date`, a date dimension (rest days moved to 014 + 003b).
- Team at the time of each match (`players` is Type 1; past rows show today's club).
