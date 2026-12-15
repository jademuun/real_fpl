# Operations: how work gets done in this repo

One **planner** session plus small, single-purpose **subagents**, each task in its own **git
worktree**. The goal is fewer tokens per task and no two agents editing the same files.

## Roles

| Role | Where | Model | Does | Never does |
|---|---|---|---|---|
| Planner (main session) | `~/repos/real_fpl` on `master` | the session's default (Opus) | talks with the human, writes specs, creates worktrees, merges PRs | write feature code |
| `researcher` | any worktree, read-only | Haiku | finds where things live, answers factual questions | edit, commit, write the DB |
| `implementer` | one task worktree | Sonnet | implements one spec, runs its checks, commits | push, merge, touch files outside the spec |
| `reviewer` | the same task worktree | Sonnet | runs tests + acceptance checks, reads the diff | edit |

Agent definitions live in `.claude/agents/*.md` (frontmatter `name`, `description`, `tools`,
`model`). Ask for one by name: "use the researcher to find where `decision_gw` is chosen".

**Why subagents save tokens.** A subagent starts with a fresh, empty context: it reads
CLAUDE.md and its own instructions, does the work, and returns only its final summary. The
files it opened and the test output it scrolled through never enter the planner's context, so
the planner's conversation stays short, and every later turn is cheaper to send.

**Why different models.** Searching and reading is easy work, so Haiku does it at a fraction of
the cost. Writing code to a clear spec is Sonnet's sweet spot. Judgement (what to build, how to
split it) stays with the planner. A spec that is precise enough is what makes the cheaper model
good enough.

## Files

- `PLAN.md`: the short index: Now / Next / Later, one line per task.
- `tasks/NNN-name.md`: one self-contained spec (goal, context, files to touch, acceptance checks,
  out of scope). Copy `tasks/_TEMPLATE.md`. An implementer should need nothing else.
- `CLAUDE.md`: rules only, kept short because it loads into every session and subagent.
  Reference material lives in `docs/` and is linked, so it's read only when needed.

## Lifecycle of a task

Run from the planner's home, `~/repos/real_fpl`.

```bash
# 1. Make sure master is current (--ff-only refuses to create a merge commit on master)
git switch master && git pull --ff-only

# 2. Create the task's worktree and branch in one step.
#    -b creates the branch; the last argument is the commit it starts from.
git worktree add ../real_fpl-wt/001-risers -b task/001-risers master

# 3. Give the worktree its own virtualenv (fast: uv hard-links packages from its global cache)
cd ../real_fpl-wt/001-risers && uv sync && cd -
```

4. Ask the `implementer` for `tasks/001-risers.md` in `~/repos/real_fpl-wt/001-risers`.
5. Ask the `reviewer` for the same spec and worktree. If CHANGES NEEDED, send the findings back to
   the implementer and loop.
6. The planner pushes and opens the PR (`git -C ../real_fpl-wt/001-risers push -u origin
   task/001-risers`, then `gh pr create`). The human merges.
7. Clean up after the merge:

```bash
git switch master && git pull --ff-only
git worktree remove ../real_fpl-wt/001-risers   # refuses if anything is uncommitted
git branch -d task/001-risers                    # -d refuses if the branch isn't merged
```

New specs reach `master` first, through a small **planning PR** on branch `plan/NNN-name`
that holds only the spec and its `PLAN.md` line. The human merges it, then the task branch
starts from that `master` and holds only code. Why (changed 2026-12-12): the main checkout
stays on `master`, so a spec that lived only on its task branch was invisible there until
the code was merged, and `PLAN.md` on `master` didn't show what was planned. The task's
own PR still links its spec, and the spec's later edits (status line, clarifications) go
on the task branch.

## Running tasks in parallel

Only when the specs' "Files to touch" lists don't overlap. `PLAN.md` names the serial chains.
Overlapping tasks in parallel cost more than they save: the second branch must be rebased and its
conflicts resolved, often by re-doing the work.

## Why worktrees, not clones

A worktree is a second working folder attached to the **same** repository: one `.git` object
store, one set of branches, one remote. A clone duplicates all of that. With worktrees, a commit
made in one folder is instantly visible to `git log` in every other, there is nothing to fetch
between them, and git refuses to check out the same branch in two places, which stops two agents
from committing to one branch. The linked folder's `.git` is a one-line file pointing into
`~/repos/real_fpl/.git/worktrees/`. `git worktree list` shows them all.

Gitignored files are **not** shared: each worktree has its own `.venv/` and no `data/` or
`docs/LEARNING.md`. That's why every worktree shares the one local Postgres database (`REAL_FPL_DSN`,
default `fpl`) instead of keeping its own copy.

## The database

One laptop copy, the local Postgres database `fpl`, pulled from the server with
`scripts/pull-db.sh`. Only one model task at a time may write it (`build-features`, `train`); UI
code uses a read-only session. Tests run in a separate `fpl_test` database. Never fetch on the
laptop (see CLAUDE.md).

The instance is one container named `postgres` from `compose.yaml` (kept in `~/services/postgres`,
listening on 127.0.0.1 only). Each project gets its own database and user via
`scripts/create-db.sh <name>`. `docker compose up -d` starts it; `down -v` would delete the data.

## Cost habits

- Keep the planner session for planning; hand reading and coding to subagents.
- Start a new planner session when the topic changes, instead of carrying a long history.
- Specs carry the context, so a subagent doesn't re-discover it.
- Run the full test suite once per task in the reviewer, not after every edit.
