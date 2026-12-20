# 005c: The tooltip shows the opponent's attack and defence

Area: ui   ·   Model tier: sonnet   ·   After: 005a (done)

## Goal
When hovering over a fixture, read how strong the **opponent** is in attack and in defence, so the
two numbers can't be taken for the wrong club.

## Context
Erik's feedback on 005a (2026-12-20). For a Brighton player away at Fulham the tooltip says "attack 7,
defence 6": how hard the match is for Brighton's attackers and for their defenders. It reads as if
Fulham's attack were 7 and their defence 6, which is the wrong way round.

Our `attack` difficulty comes from the opponent's **defence** rating, and `defence` from the
opponent's **attack** rating (`transform/difficulty.py`). So the opponent's attack number is
`f.defence` and the opponent's defence number is `f.attack`: the same numbers under the name of the
club they describe. High still means a strong opponent, so hard for us.

The numbers and colours on the chips are right and stay as they are.

## What to change
**1. The tooltip** (`fx_tip` in `_macros.html`, used by every page). From

    GW17: Fulham (away), 2026-12-26 15:00 UTC · attack 7, defence 6 · expected xG 1.3 for, 1.5 against

to

    GW17: away at Fulham, 2026-12-26 15:00 UTC · Fulham's attack 6, defence 7 (10 = strongest) · expected xG: BHA 1.3, FUL 1.5

- A home match reads "home to Fulham".
- The possessive is always `'s`, for every club ("Spurs's" is fine: one rule, no special cases).
- The xG part names both clubs by short name, the chip's own club first, because "for" and "against" have the
  same problem. The own club isn't on the fixture yet: `_team_fixtures` (`queries.py`) adds `club`, its short name.
- Without a rating it still says "no rating yet", and without the own club's rating the xG part is
  still left out. The predicted points at the end stay.

**2. One sentence where the chips are explained**, because the chip of an attacker shows the
opponent's *defence* number:
- My team (the note under the squad table): "For an attacker the number is the opponent's defence, for
  a defender or goalkeeper the opponent's attack."
- Stats (the note about the chips at the bottom) and Risers (the tooltip of the "Next 3" column): the same
  sentence as My team. Erik (2026-12-20): everywhere the strength numbers were added.
- Fixtures (the note at the bottom): the part "hover a chip for both numbers and the expected xG of
  these two clubs" becomes "hover a chip for the opponent's attack and defence and the expected xG of
  both clubs", and for the chosen side: "Attack shows how strong the opponent's defence is" or
  "Defence shows how strong the opponent's attack is".
- Best fixtures (the line under "All clubs, easiest first"): the same sentence as Fixtures for the side shown.

**3. The comments** above `fx_tip` and in `_team_fixtures` describe the new text.

The keys `attack` and `defence`, the `?side=` values, the switches and the headings keep their names and meaning.

## Files to touch
- `src/real_fpl/web/templates/_macros.html`, `team.html`, `fixtures.html`, `best_fixtures.html`,
  `stats.html`, `risers.html`
- `src/real_fpl/web/queries.py` (only the new `club` key and its docstring)
- `tests/test_web.py`

## Acceptance checks
- [ ] `uv run pytest -q` passes; tests that looked for the old text now look for the new one
- [ ] A test with **different** attack and defence numbers shows them under the right club, from both
      sides of one match, on Fixtures and on My team; Stats, Risers and Best fixtures show the new tooltip too
- [ ] Both venues ("home to", "away at"), no rating, and a missing own rating are tested
- [ ] No page contains the old wording ("for, ... against" in a tooltip)
- [ ] On the live database (read only), Brighton's chip for Fulham away says Fulham's attack 6, defence 7
- [ ] The chips' visible text and colour classes on `/fixtures` (both sides), `/team`, `/best-fixtures`, `/stats` and `/risers` are
      identical to master's

## Out of scope
- Any difficulty number, colour, rating or prediction; `transform/`; the CLI
- Renaming the Attack | Defence switches or the parts of Best fixtures
