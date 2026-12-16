# Data sources

Moved out of CLAUDE.md on 2026-12-09 so it loads only when needed. Decided; do not re-litigate.


**Use:** the FPL API (`fantasy.premierleague.com/api`) and the Premier League's own API
(`footballapi.pulselive.com`). Both are public JSON. Neither needs HTML parsing or a browser.

**Also use, for closed seasons only:** the vaastav/Fantasy-Premier-League GitHub mirror
(`historical:` in `config/sources.yaml`). It is FPL's own data scraped weekly into CSV, so it is
not a new source of truth, just the only place FPL's per-match history survives once a season
ends. Approved by Jade 2026-11-27 for the 2024-25 and 2025-26 backfill,
and by Erik 2026-12-16 for 2022-23 and 2023-24 (task 015). Never use it for the
current season; the live API is authoritative there. Its `teams.csv` strength and fixture
difficulty are end-of-season values: never features (leakage). Its 2022-23 and 2023-24 files have
no `opta_code`; the id is then `"p" + code` (the same value, checked on all stored players). In 2022-23,
starts, xG and xGC are 0 for GW1-15 but really unknown (found 2026-12-16, see `docs/modelling.md`).

**What we use the Premier League's own API for (task 014):** European and cup matches of that
season's Premier League clubs, and who was in each matchday squad and for how many minutes
(`cup_fixtures`, `cup_player_match`). Five competitions: Champions League, Europa League,
Conference League, FA Cup and League Cup, for 2022-23 to 2025-26 and the current season. We also
use it to fill in missing **birth dates** (only where FPL's own is empty; FPL's value always
wins), from the match line-ups and, when backfilling a past season, from its player list.
Nothing else is taken from it: no goals, xG or cards, and no Premier League matches.

**Known gap:** European qualifying rounds in August are not in the API's lists, so a club's
early European games are missing. Everything from the league phase / group stage on is there.

**Deliberately excluded**, each checked live on 2026-09-11:

| Source | Why not |
|---|---|
| FBref | HTTP 403 behind a Cloudflare interstitial. Would need a headless browser. |
| Understat | Page is now client-rendered — the old embedded `JSON.parse(...)` payload is gone. `robots.txt` is a blanket `Disallow: /`. FPL already provides xG/xA. |
| FotMob | `robots.txt` explicitly disallows `/api/*`. |
| WhoScored | Incapsula bot protection over licensed Opta data. |

If richer stats are ever needed (progressive passes, touches in box), that is an FBref problem
and needs a real browser — do not reach for Understat, it no longer works the way tutorials say.

Opta itself is not directly accessible; it's Stats Perform's commercial licensed feed. Both
sources above *are* Opta data via licensed distribution.

