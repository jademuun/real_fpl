# 012: Hello Gemini (first LLM API call)

Status: todo   ·   Area: ingest   ·   Model tier: sonnet (planned with the main agent 2026-12-12)

## Goal
`uv run real-fpl ask-llm "..."` sends a prompt to Google's Gemini API and prints the reply and
its token counts. `ask-llm --json` sends our own top 5 predicted players, asks for a structured
pick, and code checks the pick. This is step 1 of the LLM transfer-advice chain (below) and is
mainly for learning how an LLM API call works.

## Context
**The chain, and why it is split this way.** Code does the search, the LLM does the judgement.
Transfer rules (budget, 3 per club, positions, −4 hits) and the 3-gameweek sums are exact
arithmetic, which LLMs get wrong while sounding sure. So:
- 012 (this): one working API call, end to end.
- 012a: code lists every legal single transfer from the current squad (`entry_picks` + `bank`
  from `entry_gw`) with its gain in `pred_points` over the next 3 GWs, plus a "roll" row.
- 012b: Erik picks the factors; the LLM gets the top ~10 candidates, picks one or "roll",
  explains, returns JSON that code validates.
- 012c: the "optimise" button in the UI.

**Decisions (don't revisit):**
- **Plain HTTP with `requests`, no SDK.** POST to the REST endpoint
  `{base_url}/models/{model}:generateContent`. The point is to see the request and reply as
  they are on the wire. No new dependency.
- **Key**: env var `GEMINI_API_KEY` (made at aistudio.google.com). Send it in the
  `x-goog-api-key` **header, never as `?key=` in the URL**: URLs end up in logs and in the
  archive. If it's missing, exit with a one-line message saying where to get one. Never commit
  it, never print it. (A Google One / AI Pro subscription pays for the Gemini app, not the API;
  the API has its own free tier, rate-limited, where Google may use prompts to improve its
  products. Fine for FPL data. Never put the FPL entry id in a prompt.)
- **Config**: new `llm:` section in `config/sources.yaml`: `base_url`
  (`https://generativelanguage.googleapis.com/v1beta`), `model`, `rate_limit_per_sec` (keep it
  low, e.g. 0.2). The model name lives in config, not code. Use **`gemini-3.5-flash-lite`**
  (Erik's pick, 2026-12-13: cheapest and fastest for development); confirm the id in Google's
  model list and write the date checked in a comment, like the other entries.
- **The key never leaves the header.** Read it from the environment at call time and put it
  only in the session headers. Never in the URL, a log line, an exception message, the
  archive (archive request *body* and reply *body* only, never headers) or `repr()` of any
  object. On an HTTP error, print status + URL + the reply's error message, never the
  request headers.
- **Invariant 2 (raw-first) applies.** Add `Fetcher.post_json(url, body, *, label)` in
  `src/real_fpl/http.py`. It must go through the same `_archive` path as `get_bytes` (refactor
  `_request` to take the method and an optional JSON body; keep retry/backoff for 429/5xx).
  Archive the **request body** (label `generate-content-request`) and the **raw reply** (label
  `generate-content`) under `data/raw/llm/` before parsing. Leave `fetcher.conn = None`, so no
  `raw_fetches` row: the laptop DB may only be written by `build-features`/`train`.
- **Reading predictions for `--json`**: open the DB read-only (`file:...?mode=ro`, as the UI
  does). Top 5 rows of `predictions_gw` by `pred_points` for `horizon`-0 gameweek of the live
  `decision_gw` (highest for the current season) and the current `model_version` (latest
  `created_at`; see `docs/contracts.md`). Send name, team, position, price, `pred_points`,
  `opta_code`. If no predictions: say "no predictions yet" and stop.
- **Structured output**: in `generationConfig` set `responseMimeType: "application/json"` and a
  `responseSchema` for `{"pick": string, "reason": string}`. Then code checks it: the JSON
  parses, `pick` is one of the 5 `opta_code`s sent. If it isn't, print the raw text and exit
  non-zero. Never trust the model's output unchecked.
- **Print token counts** from `usageMetadata` (`promptTokenCount`, `candidatesTokenCount`,
  `totalTokenCount`), so Erik sees how big a prompt is.
- Pure parts (build the payload, pull the text out of a reply, read usage, validate the pick)
  go in `src/real_fpl/transform/llm.py`: no network, no DB, tested on a committed sample.
  Network + archive in `src/real_fpl/llm.py`.
- Comments explain *why* (this task is for learning): what each part of the request body is
  for, why structured output plus validation, why the key goes in a header.

## Files to touch
- `src/real_fpl/http.py` (add `post_json`, method-aware `_request`)
- `src/real_fpl/llm.py` (new: client, reads key + config, archives, calls transform)
- `src/real_fpl/transform/llm.py` (new: pure functions)
- `src/real_fpl/cli.py` (new `ask-llm` command: positional prompt, `--json` flag)
- `config/sources.yaml` (`llm:` section)
- `tests/test_llm.py`, `tests/fixtures/gemini_generate_content.json` (a real reply, trimmed,
  with no key in it), `tests/fixtures/gemini_generate_content_json.json` (a structured reply)
- `docs/LEARNING.md` (new section: anatomy of an LLM API call; tokens; structured output and
  why code still validates; free tier and data use)
- `PLAN.md` (this task's status line only)

## Acceptance checks
- [ ] `uv run pytest -q` passes with no network access and no `GEMINI_API_KEY` set
- [ ] Tests cover: payload has the prompt and schema; text + usage pulled from the sample
      reply; a pick outside the shortlist is rejected; a reply that isn't JSON is rejected;
      `post_json` archives before returning (use `tmp_path` and a mocked session)
- [ ] A test sets a fake key (`AIzaFAKE...`), makes a mocked call that succeeds and one that
      fails (HTTP 400), and asserts the fake key appears in neither archived file, in no
      exception message and in no captured stdout/stderr
- [ ] With no key: `uv run real-fpl ask-llm "hi"` prints the one-line hint and exits non-zero
- [ ] With Erik's key: `ask-llm "In one sentence, what is FPL?"` prints a reply and token counts
- [ ] With Erik's key: `ask-llm --json` prints a validated pick and reason from the top 5
- [ ] New `.json.gz` files appear in `data/raw/llm/generate-content{,-request}/`; `grep -r`
      over them finds no API key
- [ ] `git grep -i "AIza"` finds nothing (Google API keys start with that)

## Out of scope
- Transfer logic, factors, squad, free transfers (012a/012b), the UI button (012c)
- An SDK, other providers, caching replies, chat history / multi-turn
- Writing anything to the database
