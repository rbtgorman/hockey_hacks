# Hockey Hacks: notes for Claude

This file is the project's memory. Claude Code reads it at the start of every session,
on the owner's PC or in the cloud, so nobody has to resume an old conversation.
Keep it true.

## Start of every session

1. On the PC, run `git pull` first. (Cloud sessions start from a fresh copy.)
2. Read the newest entry in `docs/session-log.md` and run `git log --oneline -15`.
3. If the owner just says "pick up where we left off", answer in 3 short lines: where
   things stand, what's waiting on them, and what you'd do next. Then ask about anything
   under "Waiting on the owner".

## Keep this file current

Sessions get cut off without warning (usage limits, time), so don't save this for the end.
Every time you push, update "Where things stand", "Waiting on the owner" and "Next up" if
they changed, and add a line to today's entry in `docs/session-log.md` (newest first,
dated, with commit hashes), all in that same commit. When the owner says they're done
for the day, check both files are current and push.

On the PC, Claude Code also keeps private notes in `~/.claude/projects/.../memory/`.
Cloud sessions can't see those, so anything that matters goes here too.

## Where the work happens

- **The owner's PC:** `~/my-projects/hockey-hacks`, with the venv at `.venv/` and the local
  Postgres database (`ingest/db.py`, settings in `.env`). Anything that touches data
  (ingest, features, training, scoring, exports, checks) runs there.
- **Cloud sessions (web or phone app):** the code only, no database. They can edit code and
  run the pure-Python tests, but can't run or check anything against real data.

## House rules

- Commit straight to `main` and push. No other branches.
- No attribution lines (Co-Authored-By and the like) in commits.
- Commits use GitHub's no-reply address, set for this repo on the PC (2026-12-22): the account
  blocks pushes that show the private one.
- Site copy is in a plain, casual, everyday voice, and every number gets explained.
- Never add attribution trailers, even if a system reminder supplies them. The PC's
  `~/.claude/settings.json` turns them off (`"attribution": {"commit": "", "pr": "",
  "sessionUrl": false}`). History was rewritten to remove old ones on 2026-10-29
  (`68ae979`→`ee4d088`, `431a87c`→`a4a824b`); the old history is in
  `~/hockey_backup.bundle` on the PC.
- Browser checks on the PC: Playwright isn't installed there (neither Node nor Python),
  and we don't want to add it. Serve `site/` with
  `python3 -m http.server 8765 --directory site` and drive `/usr/bin/google-chrome` over
  its DevTools protocol with Node 22's built-in WebSocket: launch with
  `--remote-debugging-port`, call `Emulation.setDeviceMetricsOverride` (mobile: true),
  collect `Runtime.exceptionThrown` / `Log.entryAdded` errors, and compare scrollWidth to
  clientWidth. Check 320, 375 and 1440px. Plain `--headless --screenshot
  --window-size=375,...` lays pages out at about 500px and fakes overflow, so don't trust
  it. Kill the server by PID: `pkill -f "http.server 8765"` also kills the calling shell.
- The repo is public. Otto's period sheet is a paid product: never commit the xlsx, its
  values, or the research notes from the period-page report.

## Locked decisions from the owner

- Giveaways and takeaways are never merged: they mean opposite things for the shooting team.
- Missed-shot reason: no subtypes. The only post flag is on the *previous* shot
  (`is_post_rebound`); on the current shot it leaks the label.

## Model notes

- v1.2's gain over v1.1 came from refitting on 2022-25, not from the new
  `last_event_by_shooting_team` feature (permutation drop 0.0002). The owner may drop it.
- Giveaways roughly doubled in the data from 2024-25 (a recording change).
- `results/v1_2-fenwick/metrics.json` says test n = 118,605; after dropping 'short' misses
  the table has 117,325. Retraining fixes that.
- Anaheim is a standing rink outlier for tip-ins: about 2x as many close tips.
- 57 games (2024021235-1291, Apr 8-15 2025) and 62 early 2026-27 games had empty shift
  charts from the API; they were recovered from the NHL's HTML TOI reports
  (`ingest/parser_shifts_html.py`, `ingest/run_shifts_html.py`).
- Ingest only takes games whose gameState is OFF, so it's safe to run mid-season.
- The site is https://hockeyhacks.com (certificate live since 2026-12-22; DNS is at
  Cloudflare, keep both records on "DNS only"). hockeyhacks.netlify.app is the same site.
- Netlify deploys from `main`. `export/refresh.sh` is the in-season data refresh, run by hand.
- **Nothing should run on a schedule, on the PC or on GitHub** (owner, 2026-12-23; the PC's cron
  line is out too, only its comment is left). The automatic
  morning update went live on 2026-12-22, ran once on 2026-12-23 and was undone the same day
  at the owner's ask, along with the daily site data check on GitHub and the model tab filling
  in its own numbers. Don't bring any of it back unless the owner asks. It's all in the
  history: `1e3c35a`, `c959f4d`, `52fffa4`, `60816fc`, `839aaf9`, `74bf390`.
- **Games per season** are in `SEASON_GAMES` in `ingest/config.py`: 1,312 through 2025-26 (82
  a team), 1,344 from 2026-27 (84). `check_ingest`, the data audit and the profiles' "is the
  season over" check all read it (`ingest/season.py`). Kept when the morning update was undone:
  without it the refresh would stop around April 8. `LEAGUE_WINDOW = 1312` in `sim/ratings.py`
  is separate: it's part of the frozen v0 settings and stays.

## Where things stand

Updated 2026-12-24 (v1.4.1 live; matchup page and player colors live; simulator v0 steps 1 and 2 done, settings frozen; review steps 1a, 1b, 4 and 5 done; step 6, the search, done 2026-12-15,
second one done the same day and its pick
frozen 2026-12-15; next is step 3 at 800 games).

- **Making the code easy to explain** (started 2026-12-24, owner's ask). The owner is writing
  `model/xg.py` **by hand**: the live model in one file instead of eight. **Don't fill in its
  functions unless they ask; review it like a coworker.** Done when
  `.venv/bin/python -m tests.test_xg` passes (every shot within 1e-6 of the saved v1.4.1; a
  private solution passed in 37 s on 2026-12-24, so it can be done). PC only, not in CI.
  After it passes: point the README's step 4, `model/score_fenwick.py`, `setup.sh` and
  `report_test_to_date.py` at it, then take out the old trainers (v1 to v1.5). Until then
  they all stay: the live trainer imports them. v1.4.1's saved model and version name can't
  change before the simulator's 800-game test. The simulator's code is left alone until then.
  Everything removed is under the git tag `full-history`. The shot model page has no
  version-against-version tables now, so a refresh only updates the headline numbers, the
  calibration chart and the shot count there, plus `methods.html` and the README.
- **Home page cut down to a portfolio front page** (2026-12-24, owner's ask: simpler, and
  something to show in interviews and at networking events). `site/index.html` is now short:
  three results, how I work, "It's not just hockey", who made this. **Everything about the
  model moved word for word to `site/model.html`** ("Shot model" in the nav), and old links
  like `index.html#v13` forward there. **From now on the season-to-date numbers go in
  `model.html`, `methods.html` and the README; the home page has none to refresh** (its goal
  map updates itself). Where notes below say "home page" or `site/index.html` for the model's
  sections, read `model.html`. The one-page PDF is `site/hockey-hacks-one-pager.pdf`, printed
  from `docs/one-pager.html` in Chrome (US Letter); its numbers are fixed, like the memo's.
- **Finishers memo live** (2026-12-22, owner's ask, from the hiring-pitfalls list: end in a
  decision): `site/finishers.html`, linked from the home page and footer. A dated
  memo on data through Dec 20: **its numbers stay as they are, don't refresh them.** Script
  `diagnostics/check_finishers.py` (reads `site/data/players/` only, so it runs in the
  cloud), record `results/checks/finishers.txt`. Grade it after the 2026-27 regular season,
  games after Dec 20 only: Draisaitl + Gauthier under 11 goals per 10 xG, or the other
  eight over 12, means it was wrong. For the simulator's shooter layer: goals / xG from
  2022-25 carried into 2025-26 (best fifth 11.0 per 10 xG, worst 9.1), k about 93-100 xG.
  Past finishing was also compared with 2026-27 so far once, while writing it (same
  pattern, not on the page); no settings were picked on it.
- **Home page** has "Who made this" (`#about`; contact is
  LinkedIn and GitHub issues, owner's call 2026-12-24). `setup.sh` runs the README's
  setup in one go; it refuses if the live model's file is already there.
- **Matchup page live** (2026-12-16, owner's go): `site/matchup.html?a=EDM&b=TOR&season=`,
  linked from the Teams & players page (a picker) and every team page; not a nav tab. Reads
  only `profiles_index.json`, `team_board.json` and the two `teams/` files, all in the
  browser; no exporter of its own. No predictions on it: win chances only if v0 passes the
  800-game test. `PAIRS` in the page lines up offense with defense; any new team metric
  shows up under "The rest" by itself. During a season, players whose current team is
  another one are left out. Explained at `methods.html#matchup`.
- **Player pages and the player search are in the colors of the player's current team**
  (2026-12-16, owner's ask). `team` in `profiles_index.json`'s player list is now the team
  of their latest regular-season game (it was the team with the most games that season,
  wrong for midseason trades). Player pages keep those colors whatever season is showing.
- **Second simulator search done** (2026-12-15, `python -m sim.pick --lower`, 144 lower
  settings, 35 min, `results/sim_v0/search2/`). Pick H 10, K5 1, Kst 2.5, keep 0.5: log
  loss 0.66990 (0.0037 better than Elo, -0.0006 to 0.0079), **calibration slope 1.089
  (0.921 to 1.264), so all three pass rules hold on the build seasons**. **Frozen
  2026-12-15 (owner's go) in `results/sim_v0/selection.json`: no re-picking.** Don't rerun
  `sim.pick`, which would overwrite that file.
- **Until the 800-game test is done, v1.4.1-fenwick MUST keep scoring 2026-27 into
  `shot_xg`, even if a newer model (v1.5 or anything after it) goes live on the site.** The
  frozen settings name it (`"xg_model": "v1.4.1-fenwick"`) and `sim/data.py` reads only its
  rows. **What breaks if it stops:** `refresh.sh` scores with `DEFAULT_VERSION` in
  `model/score_fenwick.py` and nothing else, so after a switch new games get no v1.4.1
  rows. The simulator's query is an inner join, so those shots just drop out, with no
  error: the season is v1.4.1 up to the switch and has no xG after it, and the one test is
  void. If the live model changes, also run
  `.venv/bin/python -m model.score_fenwick --version v1.4.1-fenwick` after every table
  build, and keep its saved model on the PC (it's gitignored). Before the test, check that
  every 2026-27 shot in `shot_features_fenwick` has a v1.4.1 row.
- **First simulator search** (2026-12-15, once, 192 settings, 39 min), nothing
  frozen; its pick wasn't used. `results/sim_v0/build_report.txt` and
  `step2_notes.md`. Pick H 10, K5 5, Kst 5, keep 0.75 (the first three on the low edge of
  the grid). Log loss v0 0.67053, Elo 0.67358, home rate 0.69017; v0 minus Elo -0.0030
  (-0.0068 to 0.0009). **Calibration slope 1.285 (1.090 to 1.495) misses 1**, so v0 would
  fail pass rule 3 on its own build seasons: chances too bunched. Overtime 17.2% vs 22.1%,
  goals 5.56 vs 5.74, power-play time 4.54 vs 4.66 min.
- **Site redesigned** (2026-12-15, owner's call; the old look was "too cookie cutter",
  models were truefantravel.com and sportsbusinessleaders.com). Huge slanted capitals
  (Sofia Sans Extra Condensed, body in Sofia Sans, both served from `site/fonts/`, OFL),
  full-width blocks of black, ice (#eef3f6) and orange, panels cut like a rink corner,
  blue and red lines between sections; no boxes or rounded cards. `site/style.css` is
  shared by every page (colors, nav, footer), `home.css` is the home page, `pages.css` is
  the other six (`profiles.css` is gone, no inline styles). Text on orange is black.
  The home page's rink draws `site/data/goal_map.json` (`export/goal_map.py`, a step in
  `refresh.sh`; shootout goals out, so its total matches the model tab's). v1.4 and v1.3
  write-ups fold up (`<details id="v14">`, `"v13"`) and open from a link. Rank tags are
  white on #0f6a33 / #566067 (gray since the highlights, so blue only means "less than
  expected"; owner, 2026-12-15) / #b3122a. Linemates chart: orange #f74902 and blue #2563c9,
  validator passes on the ice background. Checked at 320, 375, 768 and 1440 px.
- **Team tiles and team pages in team colors** (2026-12-15, owner's ask): `TEAM_COLORS` in
  `site/profiles.js`, put on the page by `teamStyle()`: the grid on `profiles.html` (20px
  gaps, 14 on phones) and all of `team.html` (`body.team`: header, stripes, rules, share
  bars, the season note; rank tags keep green/gray/red on purpose). Hex values from the NHL's
  logo files and NHL.com team sites, Arizona gray. Text contrast checked (letters 3:1,
  names 4.5:1). A new or rebranded team needs a row there (no row = black tile).
- **One highlight system on every page** (2026-12-15, owner's ask: numbers and categories
  stay black, color goes behind what matters). `site/key.js` has the rules and draws the
  key (`<div data-key="luck rank best mark">`); colors are in `style.css`. Orange / blue =
  next to what you'd expect, full past 1.96 sd, light from 1.28 (goals vs xG need 3+ xG);
  green / red = league rank, full for the top or bottom 15%, light for the rest of that
  third; gold = most on the team, or the main point in the writing (`<mark>`). Rank tags
  are green / gray / red. Period page: "Put together" column and a strip of
  standout teams. Team and player pages: "What stands out" (best / worst ranks), ranks in
  season by season. Teams page: "Every team side by side" from `site/data/team_board.json`
  (`export/team_board.py`, in `refresh.sh` after profiles; reads the profile JSON only).
  Explained at `methods.html#colors`.
- **Simulator review step 5 done** (2026-12-08). Cache rebuilt once, 2022-23 to 2025-26
  (against the Nov 17 one only `ppd` changed, plus the new `ppd_cat`).
  `diagnostics/check_sim_pp_time.py` brought up to the new rule and rerun
  (`results/checks/sim_pp_time.txt`): power-play time 4.608 simulated vs 4.662 real, so
  0.054 of the 0.37-min gap is left, 0.036 of it overtime. Simulated power plays 2.828 a
  team-game vs 2.768 real in regulation: the call rates divide by seconds at a strength,
  2.2% of regulation is at none (a goalie out), and the engine plays all 60 minutes at
  one. At the real count the simulated time would be about 4.51, so part of the match is
  that offset (real power plays run 1.665 min, simulated 1.630). Call rates x overall:
  even 1.07, power play 0.86, short-handed 0.42 (was 1.08 / 0.76 / 0.35). The power-play
  0.86 is too-many-men calls: the extra man is on the shift chart (6v5 with both goalies
  in), so "before" reads +1; 193 such calls (+18 others), without them 0.74. Third
  penalties that waited: 9 calls, mean 24 s, 13.7 min in three seasons (0.0017 a
  team-game). 67 counted calls have no real power play in their window, 4 of them newly
  counted; 64 are calls against a team on its own power play, going to 4-on-4.
  **Then two fixes (owner, same day), cache rebuilt again:** (1) `power_plays()` reads
  "before" and the check only at seconds with a strength (both goalies in, 3-5 skaters a
  side), so too-many-men calls read as even strength; (2) `strength_secs(toi, length)` in
  `sim/ratings.py` counts seconds at no strength as even strength for the call rates and
  each team's average-team calls. Engine untouched. Now: call rates x overall 1.07 / 0.76
  / 0.42 (regulation 1.07 / 0.75 / 0.43), simulated power plays 2.764 vs 2.768 real,
  power-play time 4.552 vs 4.662 real (gap 0.110: overtime 0.036, outside counted power
  plays 0.018, the rest simulated ones running 1% short, 1.647 vs 1.665 min). 8 calls in
  the build seasons changed whether they count: 2 gained (2023020857 s3513, 2024020051
  s968), 6 lost (2023020295 s1182, 2024020262 s3567, 2024021014 s1066, 2025020293 s2913,
  2025021046 s3449, 2025021163 s2148); 2022-23 gained 1 (2022020758 s2172). The
  play-by-play says all 9 were real penalties; the shift chart is off. `sim_counting.txt`
  rerun. New tests in `test_sim_counting.py` and `test_sim_ratings.py`.

- **Simulator review step 4 done** (2026-12-02; in the cache since step 5). `sim/data.py`: `serve()` (when each counted power play runs: two
  in the box at most, a third waits for a spot; goals end minors by the engine's rule;
  minors that offset a major sit in the box for 2 minutes, count when deciding who has
  fewer players serving, never take a spot, never end on a goal), `power_plays()` with
  the new counting rule, the case A fix (`join_first=False` nets first), fix A in
  general form ("without" adjusts for every counted power play starting or ending from
  the second "before" was read), fix B (a major vs a minor at one second: the major
  counts, the minor offsets its first 2 minutes), F1 (offset minors in `serve()` for
  every later check), F2 (a call's own check has the call and its same-second calls in
  `serve()`; its own time in the box stays out of the adjustment), counts by the
  penalized team's strength (`ppd_cat`); events carry a 6th field, "check landed after
  a later call". `sim/ratings.py`: `call_rate` [n, 3] (even, power play, short-handed:
  counted calls against teams at that strength per second at it, same rolling window)
  replaces `pp_rate`; draw / give "average team" counts use the same three rates
  (`strength_secs()`); `game_rates()` gives `draw` [n, 2, 3]. `sim/engine.py` picks the
  rate by the penalized team's strength from who's in the box. Old rule frozen in
  `diagnostics/sim_pp_rule_old.py`. Side-by-side `diagnostics/check_sim_counting.py`,
  `results/checks/sim_counting.txt`; section 3 is the rule as it stands: review 1b's
  list 204 of 207 (left: 2023020805 and 2024020272, shift chart; 2024020275, kind 2),
  major vs minor 25 seconds, major counted 24 (2023020063 s3600 at the horn), minor 0;
  dropped vs old by second and team only 2023020041 s2400, 2023020188 s1844,
  2023020291 s1713, 2023020727 (F3 no); 2.789 power plays per team-game (old 2.714;
  regulation 2.768); 8 checks land after a later call (1 counted, none changed by
  F1/F2, no fix). Against 6a92833, 5 calls moved, all now counted: the 4 predicted
  (2023020291 s1825, 2023020012, 2023020268, 2025020303) plus 2024021241 s3421 (a call
  against away while away was itself on a power play; home's 5-on-3 goal ends away's
  first minor once the call is in `serve()`; 4-on-4 on the ice, right). Section 1
  (old netting) now has F1/F2 too, so it double-counts seconds both teams have calls
  left (note in the file); the Dec 1 run is at `1b2c424`. Tests (scripts, all pass,
  all in CI): `tests/test_sim_counting.py` (new, made-up games: every 1b kind, the
  three uncounted cases, goalie out across the window, case A, major vs minor, F1, F2;
  the F1/F2 ones fail on 6a92833), `tests/test_sim_engine.py` (+3: call rates by
  strength), `tests/test_sim_ratings.py` (leak test covers `call_rate`). The engine
  still drops a third penalty when two are in the box; `serve()` queues it (owner:
  leave it; count the calls and minutes in step 5). The cache was rebuilt in step 5.

- **Audit fixes done, all 3 groups** (group 3 on 2026-11-17, docs and loose ends).
  `docs/DATA_PIPELINE.md` section 5 marks every gap fixed, checked or left for later,
  and 4b writes up the shift fixes; its guards table is current. `docs/FINDINGS.md`:
  'short' misses resolved (the `71a1a15` message swapped 2025-26's goals ÷ xG: it went
  0.980 -> 0.991 without them, per `results/checks/shot_drift.txt`).
  `results/checks/data_audit.txt` item 7 corrected (the "25 lost goalies" were 21 real
  pulls + 4 losses) and the audit script's goalie flag commented. `v_shots_with_onice`
  uses start < t <= end now (both `db/schema_stage_a.sql` and
  `db/migration_stage_a_onice_fix.sql`, applied; differs from the old edge on 1.44% of
  shots). `ingest/db.py` bulk inserts are one statement each (`page_size=len(rows)`),
  so `cur.rowcount` is right; `ingest_log.shots_parsed` backfilled from the tables for
  pbp (5,450 rows were low) and shifts (all 5,922); rosters were already right.
- **Audit fixes, group 2 of 3 done** (2026-11-17, shift charts): new step
  `ingest/fix_shifts.py` in `refresh.sh` (after `run_shifts_html`, `--season`), log of
  the backfill in `results/checks/fix_shifts.txt`. (1) `parser_shifts.py` skips period
  5+ only in regular-season games, like the HTML parser; the 15 playoff games past the
  1st OT got 2,453 rows from the cached JSON. (2) Lost goalies are found with the
  play-by-play: a non-faceoff, non-stoppage event whose situationCode has the goalie in
  net, with no goalie shift (start < t <= end). The HTML report's goalie shifts replace
  the API's for that team when they cover more of those events: 14 team-games in 12
  games (2022020567 home lost the whole 3rd; 2025021031 both from 43:56 on; the rest
  1-5 min, mostly OT; 2023020517 away had overlapping goalie shifts, 4,427 s in a 60-min
  game). 20 team-games miss 1-2 events with the HTML matching the API to the second:
  shift-edge timing, left alone. 3+ misses neither source covers stops the refresh
  (none now). **The audit's "25 team-games lose the goalie" was wrong**: 21 were real
  goalie pulls over 5 min (the play-by-play agrees the net was empty). (3) Shift ends
  clipped to the period's last period-end event, never below the start: 3 rows, all
  2024021158 OT. Stdlib helpers in `ingest/shift_checks.py`, tested in CI
  (`tests/test_shift_checks.py`, plus a playoff-OT case in `test_parser_shifts.py`).
  Profiles re-exported: team 5-on-5 time up 16-17 min in a season for CBJ and NYI
  (2022-23) and CBJ and FLA (2025-26), under 3 min elsewhere, no 2026-27 team change;
  17 team ranks moved 1 place (3 tier colors); player 5-on-5 time up to +8 min;
  goalie TOI fixed (e.g. +23 min, and -13.8 min for the overlap). Nothing that feeds
  xG reads shifts, so no rebuild or rescore.
- **Audit fixes, group 1 of 3 done** (2026-11-11): problems now stop `export/refresh.sh`
  before anything is scored or exported. `features/build_features_fenwick.py` exits 1 if
  a must-be-zero check isn't 0 (`MUST_BE_ZERO`: missed-shot goals in check 3, checks 8,
  11, 12). New step `ingest/check_ingest.py` (after the shift steps) stops on
  completeness (games not OFF, non-ok ingest_log rows except "not official yet", games
  missing an ok pbp/shifts/rosters row, finished seasons not exactly 1 to their `SEASON_GAMES`, in-season
  gaps that the API says are official), goals that don't add up, or any dropped shot.
  Parse warnings are counted per game into ingest_log (migration
  `db/migrations/004_ingest_log_warnings.sql`: `parse_warnings`, `shots_dropped`,
  `warning_sample`; the parser's new `ParseResult.shots_dropped`), backfilled for all
  5,877 games (0 warnings), and printed at the end of a refresh
  (`check_ingest --report-warnings`). CI now runs `tests/test_parser_actors.py` (which
  also tests the dropped-shot count) and `tests/test_priors_fenwick.py`. CI passed with both
  new tests on the run for `e30484a` (owner checked). The first full refresh with the new
  stop steps (2026-11-16) passed: exit 0, 0 parse warnings, 0 dropped shots.
- **Data pipeline audit done** (2026-11-11). Code half (cloud):
  `docs/DATA_PIPELINE.md` maps every source, step, guard and known problem and ranks 10
  gaps. Data half (PC, read-only): `diagnostics/check_data_audit.py`, results with a
  summary on top in `results/checks/data_audit.txt`. The data is clean where it matters:
  every season complete, goals add up to the final score in all 5,877 games, blocked
  shots carry the shooter's team (gap 4 is a non-issue), one starter per team-game with
  no fallback, 30 re-downloaded games unchanged apart from one penalty's length (15 -> 5
  min), shot-table must-be-zero checks all 0. Strength from `situationCode` vs the shift
  charts disagrees on 0.23% of unblocked shots. Two small shift issues, fixed in group 2: the API shift
  parser dropped periods 5+ (15 playoff games with 2+ overtimes had no shifts after the
  1st OT), and the shift chart lost the goalie in 14 regular-season team-games (the
  audit's list of 25 was mostly real goalie pulls; see group 2). The owner
  wants to be able to explain every step, so no fixes until they pick.
- **Linemate points check done** (2026-11-17, read-only side question,
  `diagnostics/check_linemate_points.py`, `results/checks/linemate_points.txt`, FINDINGS
  "Linemates' points"). Lift (both-got-a-point games ÷ each pair's own rate x rate) grows
  with share of ice time together: all strengths 1.03 -> 1.55, 5-on-5 1.05 -> 2.14, power
  play 0.73 -> 2.75; same-goal share up to 80-90%. 20+ games-together tables agree;
  2026-27 so far agrees. Fixed seed, two runs identical. Ranges hold each pair's rates at
  full-data values (0 estimates outside their range). SIMULATOR.md's shooter layer notes
  that simulated points should go to on-ice scorer + up to 2 assisters.
  **On the site** since 2026-11-17: `site/linemates.html` ("Do linemates score together?",
  not a nav tab; linked from a short `#linemates` section on the home page and from the
  home and methods footers; cache header in `netlify.toml`). **Two kinds of numbers on it** (2026-12-21):
  - *Fixed:* the four finished seasons, 2022-23 to 2025-26 (everything outside the "This
    season so far" section), typed in from `results/checks/linemate_points.txt`. They're
    also saved in `results/checks/linemates_four_seasons.json` (`export.linemates
    --four-seasons`, about 3.5 min, already run; no need to rerun). All matched on 2026-12-21.
  - *Updates itself:* "This season so far" (`#season`), drawn from `site/data/linemates.json`
    by `export/linemates.py`, last step of `refresh.sh`, 14 s. Never type this season's
    numbers in by hand. The exporter's `compare()` picks same / lower / higher (is the
    four seasons' lift *at the same number of games* inside this season's range, at two
    decimals; owner's rule); test
    `tests/test_linemates_export.py`, in CI. No guessed reasons in the text.
  - *Lifts climb during a season* (`diagnostics/check_linemates_early.py`,
    `results/checks/linemates_early.txt`): all four finished seasons' power-play lift was
    lower at 584 games too (2.34-2.72), so full seasons aren't a fair comparison partway
    through. The same-point numbers are in `results/checks/linemates_same_point.json`, every
    N, worked out once (`export.linemates --same-point`, 27 s; rerun only if the four
    seasons change). Full-season numbers sit beside them on the page, for reading only.
  - *Next season (October 2027):* the exporter switches by itself once the first 2027-28
    game is official, and its seed is the season's number. By hand: change `refresh.sh`'s
    default `SEASON` to 20272028, or no new games load, and in `ingest/config.py` add
    2027-28's line in `SEASONS` and its number of regular-season games in `SEASON_GAMES`
    (the refresh stops without that number). Until then the section keeps
    2026-27's final numbers under "so far", dated. The four seasons stay as they are;
    adding 2026-27 to them is the owner's call (`MAIN_SEASONS` in the check script, rerun
    it, `--four-seasons` and `--same-point`, and retype the page's fixed numbers).
  Chart colors are
  the site's orange (#f74902, 5-on-5) and blue (#3987e5, power play), checked with the
  dataviz palette validator against the card surface. Checked at 320, 375 and 1440 px.
- **Simulator v0, step 1 built** (2026-11-17, `sim/`): `data.py` (per game and team:
  seconds, v1.4.1 xG and goals at each strength from the shift charts; power plays from
  penalty calls netted by length and confirmed by a drop in the penalized team's skater
  edge; two minors on one player at once = one 4-minute; cached in gitignored
  `sim/cache/`; refuses 2026-27 without `allow_test`), `ratings.py` (six ratios to
  league, recency halving every H team games, off-season `keep`, K in games, league
  numbers from the last 1,312 games on earlier dates, home multipliers split
  sqrt-symmetric), `engine.py` (vectorized event simulation, analytic 3-on-3 overtime and
  shootout), `elo.py`, `evaluate.py`. Tests (numpy, PC only, not CI):
  `tests/test_sim_engine.py`, `tests/test_sim_ratings.py` (leak test on made-up games).
- **Simulator v0, step 2 in progress, nothing frozen** (2026-11-17). `sim/pick.py` is
  committed as work in progress: grid H {10,20,40,80} x K5 {5,10,20,40} x Kst {5,15,40}
  x keep {.25,.5,.75,1}, stage 1 at 1,000 sims (same seed), top 5 rerun at 10,000; Elo
  grid K x home bonus x keep; writes `results/sim_v0/` (selection.json, grids,
  build_predictions.csv, build_report.txt). The engine now also counts simulated power
  plays drawn (`pp_drawn`). The first full search was stopped in stage 1 at the end of
  the day, so there are no results; `results/sim_v0/` doesn't exist yet. A 2-setting
  smoke test (200 sims, scratch only) showed: v0 beats the home-win rate clearly and is
  near Elo; v0's calibration slope about 1.25 (chances too bunched); overtime 17%
  predicted vs 22% real (no score effects); goals 5.59 vs 5.74 a game (extra-attacker
  goals fall outside every strength); power-play time 4.30 vs 4.66 min per team-game.
- **Simulator review 1a done: the power-play time gap** (2026-11-18, read-only,
  `diagnostics/check_sim_pp_time.py`, `results/checks/sim_pp_time.txt`; middle setting
  H 40, K5 10, Kst 15, keep 0.5). Counts match: 2.69 power plays per team-game, sim and
  real. The gap (4.29 sim vs 4.66 real) is length: 1.60 vs 1.70 min a power play. Parts:
  overtime power play 0.036 min (the sim has none), real power-play seconds outside
  every counted power play 0.054 (short runs under 10 s only 0.006, so line-change
  timing is tiny; 6-skater seconds 0.028 min a game; long runs mostly inside calls
  power_plays() didn't count), and 0.283 inside counted power plays. Cause of the last:
  real calls against a team are 2.98 per 60 at even strength, 2.08 on the power play,
  0.97 shorthanded (1.08 / 0.76 / 0.35 x overall), while the engine uses one rate, so it
  makes too many 5-on-3s and 4-on-4s. A scratch test with those multipliers (engine copy
  in the scratchpad only, not committed): 4.29 -> 4.49 min, length 1.67, count 2.70,
  goals and OT share unchanged. Also: real 4-on-4 is 0.76 min a game vs 0.31-0.40
  simulated, because netted (coincidental) calls are never simulated. `sim/data.py`:
  per-second counting moved to `on_ice_counts()`, and `power_plays(..., events=)` can
  list its calls; output identical to the cache (xG sums differ by 2e-15 only, float
  order: the shots query has no ORDER BY), so no rebuild needed for that.
- **Game simulator: plan written** (`docs/SIMULATOR.md`). The owner OK'd the
  direction on 2026-11-11 with five changes, all in the plan now (2026-11-17): teams rated
  on power plays drawn and given up (from the shift charts, not raw penalty calls; double
  minors 4 min) with a check of simulated minutes per strength against the shift charts;
  an off-season pull toward average, picked like the other settings; the calibration pass
  rule is one overall slope/intercept check (ten groups stay as the picture); the goalie
  and shooter layers get one test, on 2026-27 after the first 800 games: the final
  version (v0 plus whatever layers were kept on the build seasons) against v0 on the
  same games, with only publish-time information (owner, 2026-11-17); and "ratings aren't adjusted for
  opponents" under what v0 leaves out. Team-level v0 first, then goalie and shooter
  layers. Built and picked on 2023-24 to 2025-26, tested once on 2026-27 at 800 games
  against the home-win rate and plain Elo.
- **Live model:** v1.4.1-fenwick (`model/train_v1_4_1_fenwick.py`, log
  `results/v1_4_1_fenwick_train.log`, results in `results/v1_4_1-fenwick/`). It's v1.4's
  features, settings, recency weights and distance constraint refit on the stoppage-fixed
  table, 1692 trees (the v1.5 "baseline"), replacing v1.4 on principle. 2026-27, reported
  only, same fixed shots: log loss 0.22622 vs v1.4's 0.22618, AUC 0.7823 both, O/E 0.998 vs
  1.001, tip-in O/E 0.904 both. v1.4's older 0.22565 had the leak in it. `model/score_fenwick.py`
  defaults to it and exports (period page, profiles) use it. **v1.2, v1.3 and v1.4 rows are
  kept in `shot_xg`** (owner's call); the v1.4 rows were scored on the table before the fix.
  The scorer only replaces its own version's rows. The saved model is gitignored, so it's
  only on the PC; rerunning the trainer rebuilds it.
- **Data is through 2026-12-22** (refreshed 2026-12-24: 600 games in 2026-27, 6,192 games
  and 528,298 attempts in all; 0 parse warnings, 0 dropped shots, must-be-zero checks 0).
  Only v1.4.1 scores the new games in `shot_xg`, and every 2026-27 shot has its row
  (49,167). The site and the PC's database match.
- **Site's 2026-27 numbers come from `results/test_to_date/`** (`model/report_test_to_date.py`,
  log `results/test_to_date.log`): every saved model (v1.4.1, v1.4, v1.3, v1.2) rescored on
  the test season as it stands, report only. Rerun it after a refresh before touching the
  copy. Training-time `results/<version>/` files stay frozen. The report prints loader
  output first; the log keeps only from the "to date:" line down. Through Dec 22: log loss
  v1.4.1 0.22865, v1.4 0.22859, v1.3 0.22889, v1.2 0.23064; O/E 1.020; AUC 0.7812. v1.4's
  edge over v1.3 was 0.0002 at launch, gone on Nov 9, 0.0003 now; the copy says it goes
  back and forth.
  The run also writes `site/data/model_checks.json`, which feeds the filters on "Where it
  still struggles" (distance, angle, shot type, strength, play before; 500+ shots), so
  that section updates itself. Each bar shows the luck range, 100 ± 196/sqrt(xG): through
  Dec 22 only wrist/snap (104) is outside it, barely.
- **v1.3-fenwick** (`model/train_v1_3_fenwick.py`, log in `results/v1_3_fenwick_train.log`):
  trained on 2022-23 to 2025-26 with recency weights (half-life 1 season). Chosen on late
  2025-26 (log loss: recency h=1 0.22100, h=2 0.22113, era flag 0.22129, plain retrain
  0.22168; `results/v1_3-fenwick/selection.csv`). 2026-27 through Dec 22: AUC 0.7810,
  O/E 1.025, tip-in O/E 0.898 (v1.2 on the same shots: 0.7748, 1.023, 0.791).
- **Site copy is on v1.4.1** (`site/model.html`, `site/methods.html`): headline
  stats and calibration chart from `results/v1_4_1-fenwick/`, "What changed in this version:
  closing a leak" (`#v141`, the stoppage story, called the whistle on the page), then
  fine-tuning (`#v14`) and tip-ins (`#v13`, which the profile pages' xG note links to),
  "Where it still struggles" (filters, drawn from `site/data/model_checks.json`), and "Why xG doesn't know who's
  shooting" (`#finishing`, the ~8% story). When 2026-27 fills in, refresh those numbers from
  `results/test_to_date/`.
- **Rink check done, no fix** (2026-11-10, `diagnostics/check_rinks.py`,
  `results/checks/rinks.txt`, FINDINGS "Checking rinks for scorekeeping"). Owner's rules:
  group by `games.venue` (20+ games a season), 2022-23 to 2025-26 each season on its own,
  compare against the same teams' other games, ranges from game resamples, report only.
  Recorded distance differs by rink beyond chance (about ±1 ft; EDM, MTL closer; MIN, SEA
  farther in both the shooter- and defender-matched comparisons), but matched goals / xG
  doesn't: no rink clears 1 in any season, and the gaps' implied effect (1 ft = about 5% of
  xG) mostly doesn't show up. Anaheim's close tip-ins are a tip-in habit (more tips, logged
  closer), not a wider close-shot pattern.
- **Leaderboard** has a Test season column; runs whose test season was in progress are
  marked "to date" (`model/reporting.py`).
- **Stoppage leak fixed in the table** (2026-11-04, see `docs/FINDINGS.md`): 170 shots had
  a stoppage the shot itself caused (review, challenge, goalie froze it) as their previous
  event, 57% goals, and v1.4 learned it (97.8 xG on 97 goals). `shot_prev_any` now skips
  stoppages; check 12 in the build guards it. v1.4.1 is the refit on the fixed
  table. Penalty shots are separate ('penalty' event, typeCode PS) and fine.
- **Shooter (v1.5) and goalie (v1.6) priors tried, neither won** (2026-11-04, details in
  `docs/FINDINGS.md`). Priors in `shot_priors_fenwick` (`features/build_priors_fenwick.py`,
  rerun after every table build if they're used; leak test `tests/test_priors_fenwick.py`).
  Late 2025-26 log loss: baseline (v1.4 recipe on the fixed table) 0.22107, v1.5 0.22110,
  v1.6 0.22123; differences inside the noise. The priors do flatten goals / xG across
  shooter and goalie fifths. 2026-27 not touched; nothing saved, scored or exported.
  Owner's rules for this work: shooter first, goalie second; baseline = v1.4's settings
  on the same table; priors from games before the shot's date only, never season-pooled;
  K on raw counts; no history = league average; keep v1.4's settings, weights and
  constraint, no search; pick on late 2025-26 log loss, test only the pick on 2026-27 once.
- **'Short' misses** were dropped from `shot_features_fenwick` (`71a1a15`). v1.3 never saw
  them, but `shot_xg` still holds old v1.2 rows for them, so always join `shot_xg` through
  `shot_features_fenwick`. `export/profiles.py` and `export/period_tables.py` do.
- **Tip-in check done** (`06ad2ae`, `results/checks/tipins.txt`). Tip-ins used to score
  about as the model expects (goals / xG 1.03 in 2022-23). They fell to 0.79 in 2025-26 and
  0.78 so far in 2026-27. It's league-wide, not a few rinks: 30 of 32 rinks logged more
  tip-ins within 10 ft per game in 2025-26. That points to the NHL labelling more shots as
  tip-ins starting in 2025-26.
- **Team and player profile pages** are live (`c5ee1ae`): the "Teams & players" tab,
  `team.html` and `player.html`, built by `export/profiles.py` from the stat list in
  `export/profile_metrics.py`.
- **Profile ranks** (owner's rules, 2026-11-03): each stat with a better direction shows a
  badge like "28th out of 32" or "45th out of 212 forwards" under "League average: X".
  `profile_metrics.rank_rows` works them out at export time and stores
  `ranks: {key: [rank, pool, tied, tier]}` in every season row (schema 2); the browser only
  reads them. 1st is best (lowest is 1st for 'low' stats). Teams rank against that season's
  teams, players against their group (F, D, G) on their season row. Only entries meeting
  the stat's minimum are in the pool, for teams too: owner chose this on 2026-11-03,
  when 10-12 teams were under the special-teams minimums early in 2026-27. Fewer than 10
  qualifiers means no rank. Ties at the shown precision share the better rank ("T-12th");
  `shown()` copies the page's rounding exactly. Thirds: k = round(n/3), top rank <= k,
  bottom rank > n - k (11/10/11 at 32): green, gray, red (colors changed in the
  2026-12-15 redesign, see above).

- **v1.4-fenwick, live 2026-11-04 to 2026-11-10** (`model/train_v1_4_fenwick.py`, logs
  `results/v1_4_fenwick_select.log` and `_final.log`, results in `results/v1_4-fenwick/`).
  v1.3's features and recency weights, plus a 50-try settings search (best: try 31, 11
  leaves, 1734 trees, `search.csv`), and xG can never go up with distance (monotone
  constraint, checked: 0 rises over 400,000 steps). The constraint costs 0.00006 log loss
  with the winning settings, 0.00029 with v1.3's (`constraint_cost.csv`). Platt and isotonic
  calibration both lost on late 2025-26 cross-fit, so there's none
  (`calibration_check.csv`). Late 2025-26 log loss 0.22071 vs v1.3's 0.22100. One test on
  2026-27: log loss 0.22565 vs 0.22587, AUC 0.7834 vs 0.7832, O/E 0.999 vs 1.003, tip-in
  O/E 0.899 vs 0.884 (`test_vs_v1_3.csv`). Rescoring reproduced those exactly (2026-27:
  1,251 goals vs 1,252.4 xG).
  The saved model (`model/artifacts/xg_v1_4_fenwick.pkl` + `_meta.json`) is gitignored, so
  it's only on the PC; `--stage final` rebuilds it identically (seeded) from
  `selection.json`. The first saved file pickled its wrapper class as `__main__.Calibrated`,
  which the scorer couldn't load; on 2026-11-04 it was re-saved under
  `model.train_v1_4_fenwick` (identical predictions) and the trainer now saves it that way.
  Don't rerun `--stage select` or look at 2026-27 to re-pick. Its
  leaderboard row shows `a4a537f` because it was trained before the script was committed
  (`f11bd9e`).

## Waiting on the owner

- **The owner is writing `model/xg.py` by hand** (left off 2026-12-24 at the first function).
  Order: `load_shots`, `split_by_season`, `season_weights`, `train`, `evaluate`. They were
  given the SQL query and the 0/1 loop for `load_shots`; the `CATEGORIES` and `NUMERIC` loops
  are theirs, and so is this question: why make the categories before splitting by season?
  `.venv/bin/python -m tests.test_xg` says which is next. Give hints and review, not answers.
- Their call: move this file and the session log to a private repo, and add a short "How I
  built this" section to the README that says how AI was used. Suggested, not decided.
- Nothing on the simulator. v0 is frozen; step 3 waits for 800 games in 2026-27.

## Next up

1. **Done, kept for the record: owner's review of simulator v0 before freezing**
   (2026-11-17, all steps done and frozen 2026-12-15). **How we work on it
   (owner, 2026-11-25):** one step at a time; after each step report what was done, the
   commit and what's next, then wait for the owner's "go". Ask before starting the
   step-2 search and before freezing `results/sim_v0/selection.json`. Never load
   2026-27 for the simulator or pass `allow_test`; the simulator work only reads data.
   The review's steps: 4 = the fixes together (case A, the new counting rule with the
   side-by-side run first, the strength-based call rates with an engine test; all sim
   tests pass); 5 = rebuild the cache once and rerun `diagnostics/check_sim_pp_time.py`,
   say what's left of the 0.37-min gap, and show the three call rates (even, power
   play, short-handed) next to the old 1.08, 0.76 and 0.35; 6 = ask, then run the
   search once and write the step-2 report (v0 vs Elo vs home-win rate with ranges,
   calibration slope and intercept, overtime and shootout share, goals a game, minutes
   at each strength, 4-on-4 noted as leaving out offsetting calls). Only make the
   changes a step asks for; if something fails twice, stop and tell the owner instead
   of trying a third way. **Owner's three additions to step 4 (2026-12-01):** (1) run the
   side-by-side first with only the counting rule changed (netting as before) against
   the prediction (about 207 newly counted with real power-play time, about 0 with
   none, about 0 dropped); if it isn't close, stop and show the owner; then add the
   case A fix and say how many calls change length or count because of it. (2)
   Condition 2 in full: an earlier power play ends on a goal the way the engine's
   `_end_one_minor()` does it: a goal by the team with more skaters ends one minor
   (least time left), only the current half of a double minor, never a major; a
   short-handed goal ends nothing; "more skaters" = fewer players in the box from
   counted penalties (the engine's way), not the shift charts. (3) The two tests that
   must stay uncounted: a call that changes nothing on the ice, and that same call
   made right after the team's own power play ends. **Step 4 now (2026-12-01):** the
   work on disk was kept and committed as work in progress. The owner asked for
   explanations (report and read-only queries, no change to `sim/data.py`): the 10
   of the ~207 still uncounted (kinds, why); the 3 newly counted with no power play,
   one at a time; the 1 dropped (2025020603, major + game misconduct then a minor 6 s
   later: why old counted it, why new doesn't, which is right); the 354 with 1-9 s by
   cause like the 1b kinds (expected: mostly an even-strength call with a power-play
   goal seconds later, which the engine counts in `pp_drawn` too) and what the new
   counting does to power plays per team-game (2.69 now); the other 2 of the 250 case
   A changes (totals need +251 two-minute, -247 four-minute). A bug in the rule: say
   the fix before changing anything. Then wait for the go on the tests and the call
   rates. (Done 2026-12-01; then A and B made, rerun not close, gaps F1-F3 traced.)
   Then F1 yes, F2 yes, F3 no (owner, 2026-12-01).
   **Step 4 done 2026-12-02** (see Where things stand): F1, F2, the tests, the call
   rates by strength in ratings and engine; rerun close to the prediction.
   **Step 5 done 2026-12-08** (see Where things stand). It asked: the cache sim.pick reads is
   `load(HISTORY + BUILD, refresh=True)` (2022-23 to 2025-26; files are named by
   their seasons, so rebuild exactly that list); say how many calls and minutes the
   third-penalty-waits difference affects, and put it in the step-2 report.
   **Leftover job, during the step-6 search** (the search only reads the cache file,
   so it can't be changed by it): `export/refresh.sh` (data through Nov 24), then
   `model/report_test_to_date.py`, then the model tab's 2026-27 numbers
   (`site/index.html`, `site/methods.html`); these may write to the database and site,
   the simulator still only reads. Commit it on its own, report it apart from the
   search. **selection.json:** `sim/pick.py` types frozen="2026-11-17"; don't commit it
   until the owner says freeze, then put the real date in. Done when steps 4-6 are
   done, the owner has read the step-2 report, and the model tab is current. Items:
   a. Done 2026-11-18 (see Where things stand). **Owner's call (2026-11-25):** (1) yes to
      penalty-call rates that depend on the penalized team's strength (even, power play,
      shorthanded), from the same rolling league window as the other league numbers;
      each team's "average team" call counts use the same three rates, so the ratings
      and the engine count calls the same way. Goes in with the 1b fix (step 4 of the
      review). (2) Offsetting (netted) calls stay out of v0: listed under "What v0
      leaves out" in `docs/SIMULATOR.md`; the step-2 report notes it next to the 4-on-4
      minutes.
   b. Real-game check done 2026-11-25 (`diagnostics/check_sim_scrums.py`,
      `results/checks/sim_scrums.txt`). Case A, 2+2 on one player vs a 2 on the other
      team at the same second: 385 times, `power_plays()` gives a 4-minute power play
      244 times, the ice shows 2 minutes and no 4-on-4. **Owner: fix it** (net first,
      then join a player's leftover 2+2 into a 4), tests on made-up penalties for 2+2 vs 2
      (one 2-minute) and 2+2 alone (one 4-minute). Case B, a major plus a minor on one
      player with no major against: 8 times. **Owner: leave it** (in "What v0 leaves
      out"). Fights with an extra minor (301) were already right. Neither case is in the
      188 uncounted-call runs. Those are missed power plays, 220 calls with 10+ s of
      power play in their window: a power-play goal at the call's second (51), a goal
      1-10 s after (35), the earlier power play running out within 10 s (43), the
      goalie pulled 10-30 s after (40), the shift chart early (19), penalty waiting
      for a box spot (8), another call soon after (11), other (13). **Owner: count
      them** (counting rule OK'd 2026-11-25). The rule: a call left after netting counts
      when the shift charts show the penalized team more short-handed than it would
      have been without it. "Before" = the team's best skater edge in the 15 s before
      the call; "without the call" = before + 1 for each counted power play against
      it that has ended by the check; check 10 s after the call, or the last second
      before a goal by the drawing team or another call if sooner (at least 1 s
      after), or 10 s after its first earlier penalty ends if it's already 2 down,
      or the first second with both goalies in inside the call's window if a goalie
      is out; count it if the edge at the check is lower. The call-rate table uses
      the same "before". **Owner's four conditions:** (1) sort penalties by time
      before processing them; (2) use the engine's goal rules to decide when an
      earlier power play ends (a minor ends on a goal by the power-play team, a major
      doesn't); (3) the 15-second "before" window also stops at the end of either
      team's last power play, not only at the previous call; (4) before rebuilding
      anything, run the old and new rules side by side: newly counted with real
      power-play time about 207, newly counted with none about 0, dropped about 0;
      explain any that differ. Tests on made-up penalties: one per kind the rule now
      catches (goal at the call's second, goal 1-10 s after, earlier power play runs
      out, goalie pulled, shift chart early, waiting for a box spot, another call
      soon after), plus two that must stay uncounted.
   c. Any change to `sim/data.py`: rebuild the cache (`load(..., refresh=True)`) and
      rerun the step-2 search (`.venv/bin/python -m sim.pick`, about 30 min on 4 workers;
      stop it by PID, not `pkill -f`).
   d. CI: done 2026-11-25, `tests/test_sim_engine.py` and `tests/test_sim_ratings.py` in
      the reporting-tests job, `sim` in the compileall line (both pass on the PC); the
      owner checks the run.
   e. Step-2 report: v0 vs Elo directly, with the range on the gap. Only then freeze
      `results/sim_v0/selection.json`.
2. **Simulator step 3, next**: test v0 once on 2026-27 at 800 games (not before), with
   the settings in `results/sim_v0/selection.json` as they are. First check that v1.4.1
   scored every 2026-27 shot (the guard under "Second simulator search done").
3. **Left from the audit, for later** (owner, 2026-11-11): late corrections (gap 5),
   keying `shot_xg` on game and event instead of shot_id (gap 7), the 0.23% strength
   disagreement (gap 3).

Standing decision from the owner (2026-11-04): **shooter and goalie skill stay out of the
live xG, for good**, finishing priors included. "Goals minus xG" and "goals saved above
expected" only mean something if xG doesn't know who's shooting or who's in net. That skill
becomes a separate layer later, for the game simulator.

Still open, lower priority: keep refreshing the model tab's 2026-27 numbers as the season
goes (refresh.sh, then report_test_to_date; last done 2026-12-24), and with them the
README's game counts and its "through" table (last done 2026-12-24). The EDGE goalie comparison from FINDINGS is
now part of the simulator's goalie layer.

Loose ends: there's no scheduled refresh, on purpose (`export/refresh.sh` runs by
hand on the PC). Each refresh commits a few hundred small files under `site/data/`, and player
names come from play-by-play, so they show as "C. McDavid".
