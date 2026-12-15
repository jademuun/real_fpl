# Plan

The short index of work. Each line points to a self-contained spec in `tasks/`. The planner
(main session) edits this file; implementers update only their own task's status line.
How the workflow runs: `docs/operations.md`.

## Now
| # | Task | Area | Status |
|---|---|---|---|
| 014 | European and cup matches (no spec yet: find a source first) | ingest | todo |
| 003b | [Better P(plays) from who starts (experiment)](tasks/003b-p-start-features.md) | model | paused (2026-12-15; after 014) |

**014 comes before 003b** (decided 2026-12-15): clubs rotate around midweek European and cup
matches, so rest and rotation features without them would be wrong for the clubs that rotate most.
Needs past seasons too (2024-25, 2025-26): the model learns from those. First candidate: the
Premier League's own API, already an approved source (`docs/data-sources.md`); whether it serves
other competitions is **not checked yet**.

003b changes `features/model_rows.py` and `model/train.py`: not in parallel with 004.

## Done
001, 003, 003a, 006, 010, 011, 011a, 012, 012a, 012b, 012c, 013 (all merged; specs in `tasks/`).

## Next
| # | Task | Area | Status |
|---|---|---|---|
| 004 | [DEF bias + last-season features](tasks/004-def-bias-last-season.md) | model | todo |
| 002 | [Targets for best-fixture clubs](tasks/002-fixture-targets.md) | ui | todo |
| 005 | [Schedule-adjusted strength](tasks/005-schedule-adjusted-strength.md) | model | todo |
| 007 | [Set-piece takers](tasks/007-set-piece-takers.md) | model | todo |
| 008 | [Position-aware defensive contribution](tasks/008-defensive-contribution.md) | model | todo |
| 013a | [Nightly backup on the server](tasks/013a-nightly-backup.md) | ingest | parked (2026-12-15; until Erik asks) |
| 009 | [Injury news return dates](tasks/009-injury-news-dates.md) | model | todo |

Serial chains (shared files, never in parallel): 003b → 004 → 005 → 007 → 008 all touch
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
- LLM transfer advice, after 012c (debrief 2026-12-14). Code computes, the LLM weighs:
  012d modes (differential / safe / fixtures / balanced): shortlist per mode = top ~8 by gain +
  the best mode-specific candidates that pass budget and club rules; merge ties (same IN, same
  gain); `config/advice.yaml` holds each mode's instructions in Erik's words; Gemini picks or
  rolls, code validates the JSON. 012e "optimise" button in the UI.
- After 003b, if it ships: re-check 012c's bench cover. Before 012d.
- Age as a feature for P: needs birth dates of players who have left the league (missing ones
  leak who left; see 003b).
- After 005: replace FPL's FDR in 012c's fixture outlook with our schedule-adjusted strength.
- News for the advice (press conferences, injuries): find a source that passes the data-source
  rules first; Gemini's own Google Search grounding is the other option. Compare with/without.
- Price-change prediction (data collection is running; needs months of snapshots).
- Server runs `build-features` + `train` after each fetch (keeps a live track record).
- `dim_date`, a date dimension (rest days moved to 014 + 003b).
- Team at the time of each match (`players` is Type 1; past rows show today's club).
