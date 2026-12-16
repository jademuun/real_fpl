# 012c-a: A "may be rested" note in the transfer advice

Area: model   ·   Model tier: sonnet (planned with the main agent 2026-12-16)   ·   After: 012c (done)

## Goal
When two transfers are nearly equal, show whether a player may be rested because he is older and just
played a full cup match. It is information only: **no prediction, gain or ranking changes.**

## Context
- **The evidence is thin, and the output must not oversell it.** 31 or older, 60+ minutes in a cup
  match, under 3.2 days before the next league match, five seasons: 190 cases, 56 players. They
  missed the start but were back within two matches 10 points more often than usual [3.5, 18.9], but
  in none of this season's 20 cases. Any drop in points was too small to measure.
- It affects one match, while a transfer is judged over three gameweeks. The estimated cost is
  0.2-0.3 points, so it should only matter between moves that close (decided with Erik 2026-12-16).
- A player's own record of being rested after cup matches did **not** predict the next time. Don't
  add it.
- Contract and its traps: `docs/contracts.md`, "cup matches".

## Definitions
"Next match" is the first league match of the player's club in the live `decision_gw`.

**The note "may be rested"** appears when all of these hold:
- not a goalkeeper, and 31 or older at the next match's kickoff (`players.birth_date`);
- a regular: started at least 60% of his listed, finished league matches this season, and at least 2
  of his last 4;
- played 60+ minutes in his club's latest finished cup match, which kicked off less than 3.2 days
  before the next match.

A missing birth date, line-up or cup table means no note, never an error.

**Plain facts**, for squad players and both sides of every candidate: age, minutes in the last 7 days
(league and cups, finished matches only), and the club's cup match within 4.5 days after the next
match, if one is scheduled.

## Output
- `transfers.py` adds these to the factors dict of 012c, for 012d to use.
- `real-fpl transfers` shows the note beside the player and the facts under `--wide`. When a note
  appears, one line below the table says: "May be rested: weak evidence, worth about 0.3 points at
  most. Use it only between moves that close."

## Files to touch
- `src/real_fpl/transform/transfers.py` (pure rules), `src/real_fpl/transfers.py` (loading),
  `src/real_fpl/cli.py`, `tests/test_transfers.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes, no network
- [ ] Tests for each condition just inside and just outside its limit; no cup match; no line-up; no
      birth date; a blank gameweek; a cup match that isn't finished yet
- [ ] `real-fpl transfers` lists the same candidates, gains and order before and after
- [ ] Report how many players in the whole league have the note today, with names

## Out of scope
- Changing points, gains or ranking; the LLM (012d); the UI; line-up or captain advice
