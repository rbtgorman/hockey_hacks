# Session log

What got done each working day, newest first. Claude adds to today's entry every time it
pushes. Commit hashes point to the details.

## 2026-12-31

- PC: refresh by hand through Dec 30 (641 games in 2026-27, 6,233 in all): exit 0, every check
  passed, 0 parse warnings, all 52,543 shots of 2026-27 have a v1.4.1 row. report_test_to_date
  rerun; shot model page, How it works and README updated (log loss v1.4.1 0.22863, O/E 1.020,
  tip-ins 91). 40-60 ft still at 112, just outside the luck range (89 to 111). Pages checked at
  320, 375 and 1440 px. (`1596943`)
- PC: `CLAUDE.md` is no longer in the repo (owner's ask). It stays on the PC.
- PC: history rewritten to take that file out of every past commit, and force-pushed with the
  `full-history` tag (owner's OK). Nothing else changed; hashes from 2026-11-03 on are new, and
  the ones quoted here were updated. A copy cloned before this needs a fresh clone.
- `model/xg.py` is untouched: the owner is writing it, starting with `load_shots()`. A throwaway
  version passed `tests.test_xg` in 30 s today, so it can still be done.
- PC: done for the day. Next: the owner's `load_shots()` in `model/xg.py`.

## 2026-12-30

- PC: refresh by hand through Dec 29 (636 games in 2026-27, 6,228 in all): exit 0, every check
  passed, 0 parse warnings, all 52,113 shots of 2026-27 have a v1.4.1 row. report_test_to_date
  rerun; shot model page, How it works and README updated (log loss v1.4.1 0.22893, O/E 1.022,
  tip-ins 91). 40-60 ft is at 112, now just outside the luck range (89 to 111). (`9a46004`)
- PC: the merged leftover branch `claude/clever-mendel-rjodn0` is deleted on GitHub (owner's OK).
- PC: history rewritten so the 23 commits by Claude are under the owner's name (their ask), and
  force-pushed. Same files, dates and titles in all 262 commits; hashes from 2026-10-30 on are
  new, and the ones quoted here were updated. Backup: `~/hockey_backup_2026-12-30.bundle`.
- PC: the tag `full-history` moved to the matching rewritten commit, same files (owner's OK).
- PC: done for the day. Next: the owner's `load_shots()` in `model/xg.py`.
- `model/xg.py` is untouched: the owner is still writing it, starting with `load_shots()`.

## 2026-12-27

- Cloud: README step 4 no longer mentions `model/xg.py` at all (owner: not for now). (`b3aae9a`)
- Cloud: README step 4 says `model/xg.py` is being rewritten by hand and isn't finished, with no
  link to it until `tests/test_xg.py` passes (owner's ask, from a review of what the public repo
  shows). Deleting the merged leftover branch `claude/clever-mendel-rjodn0` and dropping the
  topics "hockeyapp" and "hockeytech" were refused from the cloud session; the owner does those
  on GitHub. (`61507fa`)
- PC: refresh by hand through Dec 26 (611 games in 2026-27, 6,203 in all): exit 0, every check
  passed, 0 parse warnings, all 50,073 shots of 2026-27 have a v1.4.1 row. report_test_to_date
  rerun; shot model page, How it works and README updated (log loss v1.4.1 0.22853, O/E 1.018,
  tip-ins 90, 40-60 ft 110, inside the luck range). (`ee74376`)
- Owner's call: the notes stay in this repo, and no README section on how AI was used.

## 2026-12-24

- PC: done for the day. Next: the owner's `load_shots()` in `model/xg.py` (see "Waiting on the
  owner" in CLAUDE.md).
- PC: the owner's LinkedIn is on the home page and the one-page PDF (their ask). (`d254955`)
- PC: simplifying the code and site so the owner can explain all of it (their ask). Everything
  before it is under the tag `full-history`. `parse_pbp` split into small functions: 735,379
  shots and 1,951,370 context rows in 6,192 games come out identical. The shot table's notes
  cut to the ten rules (SQL unchanged). Old shots-on-goal models v2.1-v2.3 and
  `build_priors.py` removed. README has a five-step tour. Shot model page lost its version
  tables; How it works opens with five things and folds the rest. New `model/xg.py` outline
  and `tests/test_xg.py`: the owner writes the functions by hand. (`2568bc9`, home page `3e1ef9c`)
- PC: home page cut from about 11 screens to about 4 (owner's ask, for interviews and
  networking); the model's write-up moved to `site/model.html`, old links forward to it; new
  one-page PDF of the project (`docs/one-pager.html`). Checked at 320, 375 and 1440 px.
- PC: refresh by hand through Dec 22 (600 games in 2026-27, 6,192 in all): exit 0, every check
  passed, 0 parse warnings, all 49,167 shots of 2026-27 have a v1.4.1 row. report_test_to_date
  rerun; model tab, methods and README updated (log loss v1.4.1 0.22865, O/E 1.020, tip-ins 91,
  40-60 ft still 111, just inside the luck range). The biggest calibration gap is now 0.76
  points, in the fifth-highest group. "A full season is two and a half times as many shots"
  is now "a little over twice". (`29caf52`)

## 2026-12-23

- Cloud: the automatic morning update is undone (owner's ask). Gone: `export/morning.sh`, the
  season worked out from the date, the daily site data check on GitHub, and the model tab and
  How it works filling in their own numbers. Site data and pages are back to December 20,
  exactly as they were before it. Kept: 1,344 games in 2026-27 and the 84-game wording, a
  separate fix. The owner took the schedule line off the PC the same day. (`8aa2a82`, data `2c3be64`)
- PC: the one scheduled run, at 8:00, finished and pushed 600 games through December 22
  (`329f4e7`, tests passed, no failure issue); undone above.

## 2026-12-22

- PC: daily check on GitHub that fails, and so emails the owner, when the site is missing
  games finished two or more days ago (`export/check_fresh.py`, `site-data-check.yml`, tested
  on made-up schedules in CI).
- PC: the morning update is on: cron, 8:00 every day. First run Dec 23.
- PC: games per season in one place (`SEASON_GAMES` in `ingest/config.py`): 1,344 for 2026-27,
  1,312 before. `check_ingest`, the data audit and the profiles use it; a season without one
  stops with "new season not set up". Copy that said 82 games fixed on the home page, How it
  works, the period page and the README. 2026-27 still shows as in progress. (`ae0d075`)
- PC: the model tab and How it works fill in this season's numbers from
  `site/data/model_report.json` (owner OK'd the wording rules). Every slot compared with the
  live pages first: same numbers, only wording changed. (`fe04499`)
- PC: morning update job committed, schedule still off. The refresh works out the season from
  the date and stops with "new season not set up" if it has no line in `ingest/config.py`;
  tested with made-up dates. (`4a49af2`)
- PC: practice run passed: 4 min, 589 games through Dec 21, all 48,291 shots of 2026-27 have a
  v1.4.1 row, 778 files it would have committed, nothing published. It ran in a clone, before
  the push. Found on the way: 2026-27 has 1,344 games, and `check_ingest` stops above 1,312
  (about April 8); waiting on the owner.
- Cloud: hockeyhacks.com has its certificate; README and FINDINGS links point to it.
- Cloud: owner keeps GitHub as the only contact on the site; CLAUDE.md updated.
- Cloud: finishers memo (`site/finishers.html`, `diagnostics/check_finishers.py`,
  `results/checks/finishers.txt`), "The quick version" and "Who made this" on the home page,
  `setup.sh`, SIMULATOR.md's status. Pages checked at 320, 375, 768 and 1440 px. setup.sh's
  database step ran on a scratch Postgres; its Python steps were only checked for order. (`fbd3585`)
- Cloud: README brought up to date (6,176 games, the four models through Dec 20, simulator
  frozen, screenshot in `docs/home.jpg`) and its setup steps fixed: migration 002 before the
  download, `features.build_features` before the Fenwick build, and the whole model chain up
  to v1.4.1. The database setup was run on an empty Postgres; the download, training and
  exports weren't run (no database or NHL API in the cloud). (`5211463`)

## 2026-12-21

- PC: the linemates page's this-season section compares with the four seasons at the same
  number of games (owner), full seasons beside it. Through Dec 20: even strength 2.07
  against 2.13, power play 2.46 against 2.53, both "about the same" (the power play was
  "lower so far" against full seasons). (`58e6109`)
- PC: morning update built and tested, waiting on the owner's OK: uncommitted on the PC,
  schedule off, no practice run yet (see "Waiting on the owner" in CLAUDE.md). A full
  refresh with it in passed: 3 min 14 s, no new official games since Dec 20.
- PC: refresh through Dec 20 (584 games in 2026-27, 6,176 in all): exit 0, every check
  passed, 0 parse warnings, all 47,869 shots of 2026-27 have a v1.4.1 row.
  report_test_to_date rerun, model tab and methods updated (log loss v1.4.1 0.22842, O/E
  1.020, tip-ins 93; 40-60 ft still 111, just inside the luck range). (`fdbabe7`)
- PC: the linemates page's this-season numbers keep themselves current (owner's ask): new
  `export/linemates.py`, last step of `refresh.sh`, writes `site/data/linemates.json`; new
  "This season so far" section, dated; CI test. Through Dec 20: even strength 2.07 (about
  the same as the four seasons' 2.14), power play 2.46 (lower so far than 2.75, but every
  finished season was lower at 584 games too: `results/checks/linemates_early.txt`). The
  four seasons' numbers all matched `linemate_points.txt`, unchanged. Three sentences on
  the page, one on the home page and FINDINGS' by-position part corrected to fit the tables. (`c9babab`)

## 2026-12-16

- PC: refresh through Dec 15 (546 games in 2026-27, 6,138 in all): exit 0, every check
  passed, 0 parse warnings, every 2026-27 shot has a v1.4.1 row. report_test_to_date rerun
  and the model tab and methods updated (log loss v1.4.1 0.22925, O/E 1.023; 40-60 ft is
  111 now, just inside the luck range).
- PC: new matchup page (`site/matchup.html`), two teams side by side, no predictions; a
  picker on the Teams & players page and a link on every team page.
- PC: player pages and the player search are in the player's current team's colors (`985a676`). The
  exporter's "team" for a player is now the one they last played for; 10 players traded
  this season were showing their old team. Checked in Chrome at 320, 375 and 1440 px.

## 2026-12-15

- PC: refresh through Dec 14 (535 games in 2026-27, 6,127 in all): exit 0, every check
  passed, 0 parse warnings. report_test_to_date: log loss v1.4.1 0.22928, v1.4 0.22922,
  v1.3 0.22951, v1.2 0.23126; O/E 1.024; AUC 0.7810. Model tab and methods updated
  (tip-ins 92, 60+ ft 90). Step-6 search started (owner's go), running separately.
  (`a351e5f`)
- PC: site redesign on all seven pages (owner's go to push): shared `style.css`,
  `home.css`, `pages.css`, own fonts, goal map on the home page (`export/goal_map.py`,
  added to `refresh.sh`). Wording unchanged except the home page's top. Checked in
  Chrome at 320, 375, 768 and 1440 px, plus filters, search, season switch and links. (`543bc5f`)
- PC: links straight to a section (like `#v13`) landed past it once the fonts loaded;
  fonts preload on every page and the jump reruns when they're in. Checked live.
- PC: simulator step-6 search finished (`results/sim_v0/`, notes in `step2_notes.md`):
  v0 beats the home-win rate clearly and Elo narrowly (range includes zero), but the
  calibration slope is 1.285 (1.090 to 1.495) and three settings sit on the grid's low
  edge. Not frozen, `selection.json` not committed; waiting on the owner.
- PC: "Where it still struggles" has filters and a luck range on every bar, drawn from
  `site/data/model_checks.json` (new output of report_test_to_date); 40-60 ft shots are
  on it now. "Simulate games" says in progress. Second search (lower values) is next.
- PC: second search done (`results/sim_v0/search2/`): H 10, K5 1, Kst 2.5, keep 0.5, log
  loss 0.66990, slope 1.089 (0.921 to 1.264). All three pass rules hold on the build
  seasons. Not frozen; waiting on the owner.
- PC: simulator v0 frozen (owner's go): `results/sim_v0/selection.json`, H 10, K5 1, Kst
  2.5, keep 0.5; Elo K 8, home bonus 30, keep 0.7. Step 3 waits for 800 games.
- PC: team tiles on the Teams & players page are in each team's official colors, with
  sweater stripes; Arizona is gray (`TEAM_COLORS` in `site/profiles.js`).
- PC: wider gaps between the team tiles, and each team's own page is in its colors too
  (tiles were `1526897`).
- PC: highlights and one shared key on all seven pages (`site/key.js`), a side-by-side
  table of every team (`export/team_board.py`), "What stands out" on team and player
  pages, "Put together" on the period page. Fixed a stale line on How it works (said 21
  goals short; it's 80). Team pages in color were `135424f`.
- PC: middle-third rank tags are gray now, so blue only means "less than expected"
  (highlights were `5198536`).
- PC, wrap-up: checked every number on the seven pages against `results/test_to_date/` by
  script; all match (the "21 goals short" line was already fixed in `5198536`). CLAUDE.md:
  v1.3's "to date" line brought up to Dec 14, and a new guard that v1.4.1 must keep scoring
  2026-27 until the 800-game test. `step2_notes.md`: rule 3 on the build seasons is close to
  circular. Highlighting is finished and live (`5198536`, gray tags `18d219b`), nothing
  parked; the period page's key now lists gold too. Left alone: linemates.html's "this
  season so far (330 games)" is from the Nov 17 check and needs that check rerun.

## 2026-12-08

- PC: simulator review step 5. Cache rebuilt once; `diagnostics/check_sim_pp_time.py`
  brought up to the new counting rule and rerun. Power-play time 4.608 simulated vs
  4.662 real (gap 0.37 -> 0.054); call rates 1.07 / 0.86 / 0.42 x overall. Traced: the
  simulated count is 2% high (goalie-out seconds), too-many-men calls read as power
  play (0.86, 0.74 without). No fixes. Waiting on the go for step 6. (`c924eba`)
- PC: two fixes before step 6 (owner): `power_plays()` reads only seconds with a
  strength (too-many-men calls now read as even strength), and goalie-out seconds count
  as even strength in the call rates. Cache rebuilt, checks rerun: rates 1.07 / 0.76 /
  0.42, power plays 2.764 vs 2.768 real, power-play time 4.552 vs 4.662. 8 build-season
  calls changed whether they count (2 gained, 6 lost). (`e0e2d9a`)

## 2026-12-04

- Cloud: README in a casual voice gets a section on getting the data in and catching
  problems (the three steps that stop `export/refresh.sh`, what CI runs, a link to
  `docs/DATA_PIPELINE.md`); the simulator line says in progress; the folder table adds
  `diagnostics/` and `sim/`. The gambling disclaimer is gone from the README and the
  footers of `site/periods.html`, `site/linemates.html` and `site/methods.html`, and the
  `export/period_tables.py` docstring credits Otto's period charts by name. No numbers
  or data changed. (`8ff282c`)

## 2026-12-02

- PC: simulator review step 4 done. F1 (offset minors in `serve()`'s box for 2 min,
  every later check) and F2 (a call's own check has it and its same-second calls) in
  `sim/data.py`; F3 not made (owner). Rerun close to the prediction: 1b list 204 of
  207, majors 24 of 25, minors 0, all 3 with no power play counted, 4 lost calls back,
  dropped vs old only the 4 expected, 2.789 a team-game; one call nobody predicted
  (2024021241 s3421, right on the ice). 8 checks land after a later call (1 counted,
  no fix). Call rates by the penalized team's strength in `sim/ratings.py` and
  `sim/engine.py`; `docs/SIMULATOR.md` notes them. Tests: new
  `tests/test_sim_counting.py` (in CI), 3 engine tests; all three sim scripts pass.
  `check_sim_counting.py` gained section 3 (the rule as it stands); section 1 noted
  (new1 now has F1/F2). Waiting on the go for step 5. (`ac723c6`)

## 2026-12-01

- PC: simulator review step 4, work in progress from 2026-11-30 (cut off before a
  commit): new counting rule, `serve()` with the engine's goal rules, case A fix,
  counts by strength in `sim/data.py`; old rule frozen in
  `diagnostics/sim_pp_rule_old.py`; side-by-side in `diagnostics/check_sim_counting.py`
  and `results/checks/sim_counting.txt` (201 / 3 / 1 vs predicted ~207 / ~0 / ~0, plus
  354 with 1-9 s). Owner's three additions, the leftover-job plan and the selection.json
  rule recorded in CLAUDE.md. Explanations of the side-by-side next. (`c4e6f5a`)
- PC: side-by-side explained (read-only, scratch): two rule gaps with proposed fixes
  (stale "before" when the goalie is out across the window; a major vs a minor on
  the other team at one second), waiting on the owner; recorded in CLAUDE.md. (`ee0835e`)
- PC: owner's fixes A (general) and B (major counts, minor offsets) made in
  `sim/data.py`, work in progress. Rerun not close to the prediction (4 dropped vs old,
  1 no-power-play call lost); traced to three gaps (F1-F3 in CLAUDE.md); stopped for
  the owner. (`6a23dfa`)
- Owner's decisions on the three gaps: F1 yes (offset minors in `serve()`'s box for 2
  min, every later check, never counted, never ended by a goal), F2 yes (a call's own
  check includes it and its same-second calls in `serve()`), F3 no (2023020727 stays).
  Sim tests are scripts, not pytest (the pytest run earlier ran none). Plan, the
  prediction for the rerun and the extra tests recorded in CLAUDE.md. Nothing made or
  run. End of day. (`f02dc1e`)

## 2026-11-25

- PC: CI (review 1d): sim engine and ratings tests added to the reporting-tests job,
  `sim` added to compileall; both pass on the PC. (`1e3817d`)
- PC: in-season refresh through Nov 24 (385 games in 2026-27, 5,977 in all): exit 0,
  must-be-zero checks 0, 0 parse warnings, 0 dropped shots. Test-to-date report not
  rerun. (`efd5614`)
- PC: review 1b, real games (`diagnostics/check_sim_scrums.py`,
  `results/checks/sim_scrums.txt`): case A (2+2 vs 2) gives a 4-min power play 244
  times where the ice shows 2, to fix; case B (5+2) 8 times, left, in "What v0 leaves
  out". The 188 uncounted-call runs are neither: missed power plays (power-play goal at
  the call, earlier power play running out, goalie pulled, shift chart early). Counting
  rule proposed, waiting on the owner. (`1e288f3`)
- Owner OK'd the counting rule with four conditions (sort penalties by time; engine goal
  rules end earlier power plays; "before" window stops at either team's last power
  play; old vs new side by side before any rebuild) and the tests; recorded in
  CLAUDE.md with how the review is run and the test-to-date job left from the refresh.
  Step 4 not started, no code on disk. End of day. (`b6ac58d`)
- PC: owner's call on review 1a: strength-dependent penalty-call rates go in (with the
  1b fix); offsetting calls stay out of v0, added to "What v0 leaves out" in
  `docs/SIMULATOR.md`. Recorded in CLAUDE.md. (`072943c`)

## 2026-11-18

- PC: simulator review 1a, the power-play time gap (read-only check
  `diagnostics/check_sim_pp_time.py`, `results/checks/sim_pp_time.txt`). Counts match
  (2.69 a team-game); the gap is length (1.60 vs 1.70 min). Overtime PP 0.036 min,
  outside counted PPs 0.054 (short runs 0.006), the rest inside: real calls against a
  shorthanded team come at 0.35x the overall rate and against a PP team 0.76x, the
  engine uses one rate. Scratch test with those rates: 4.29 -> 4.49 min. `sim/data.py`
  refactor only (output identical). Waiting on the owner's call. (`03a4e51`)

## 2026-11-17

- PC: end of day. Simulator step 2 work in progress committed (`sim/pick.py`, engine
  counts simulated power plays drawn). The first full search was stopped in stage 1, no
  results saved, nothing frozen. Owner's review list for tomorrow is in CLAUDE.md Next up
  1 (power-play time gap, two scrum cases in power_plays(), rebuild + rerun, CI, v0 vs
  Elo gap, then freeze). (`3232290`)
- PC: simulator v0 step 1 built in `sim/` (data, ratings, engine, Elo, scoring) with
  engine-rule and leak tests (all pass). Power plays: netted calls confirmed by a drop in
  the penalized team's skater edge (fixes 4-on-4 and pulled-goalie delayed calls), two
  minors on one player = one 4-minute. 2026-27 not loaded. (`c2485c7`)
- PC: simulator plan, step 6: the layers get one test, the final version (v0 + whatever
  layers were kept on the build seasons) against v0 on the same 2026-27 games. (`f0481b4`)
- PC: refresh through Nov 16 (2 new games, 332 in 2026-27; every check passed, 0 parse
  warnings). report_test_to_date: log loss v1.4.1 0.22740, v1.4 0.22735, v1.3 0.22754, v1.2
  0.22941; O/E 1.008; AUC 0.7812. Model tab and methods updated (60+ ft now 85). (`89981eb`)
- Cloud: new page `site/linemates.html` ("Do linemates score together?"): plain-words
  write-up of the linemate check with one chart (times as often as chance by share of
  ice time together, 5-on-5 vs power play, 95% ranges, hover and a table), linked from
  the home page and the home and methods footers. Checked at 320, 375 and 1440 px: no
  errors, no sideways scrolling. (`5da8f0a`)
- PC: linemate ranges fixed: pair rates held at full-data values in every resample (the
  old ranges sat below the estimates because repeated games inflated "expected"). Same
  seed, two runs identical, 0 estimates outside their range, no estimate changed; 8 of
  the top-10 pairs' own lifts now include 1. FINDINGS updated. SIMULATOR.md shooter
  layer: simulated points go to an on-ice scorer and up to two assisters. (`ea778c1`)
- PC: read-only linemate points check (`diagnostics/check_linemate_points.py`, output
  `results/checks/linemate_points.txt`, FINDINGS "Linemates' points"). Checks passed (5
  stars' G/A match NHL.com; together never above TOI). Lift rises with link: all
  strengths 1.03 -> 1.55, 5-on-5 1.05 -> 2.14, PP 0.73 -> 2.75; 20+ games-together
  version matches; 2026-27 agrees. Seeded; two runs gave identical output. (`bdce2b0`)
- PC: simulator plan changes from 2026-11-11 written into `docs/SIMULATOR.md`: power
  plays drawn/given up instead of penalty calls (double minors 4 min) plus a minutes-per-
  strength check, off-season pull toward average as a picked setting, one overall
  calibration pass rule (slope and intercept), layers tested on 2026-27 after game 800
  vs v0 with publish-time info only, strength of schedule under "leaves out". v0 not
  started, waiting on the owner's go (`c062718`)
- PC: audit fixes group 3, docs and loose ends. DATA_PIPELINE: every gap marked
  (fixed 1, 6, 9, 10, 11; checked 2, 3, 4, 5, 8; later 3, 5, 7), group 2 write-up (4b),
  guards table current. FINDINGS: 'short' misses resolved. Audit file's "25 lost
  goalies" corrected (21 were pulls). On-ice view uses start < t <= end (applied).
  `db.py` insert counts fixed (only the last page of 100 was counted) and
  `ingest_log.shots_parsed` backfilled for pbp and shifts. Audit fixes all done. (`c725ebc`)
- PC: audit fixes group 2, shift charts (`ingest/fix_shifts.py`, new refresh step).
  Playoff 2nd+ OTs kept by the API parser and backfilled from cache (15 games, 2,453
  rows). Lost goalies checked against the play-by-play's situationCode: only 14
  team-games in 12 games really lost the goalie (21 of the audit's 25 were real pulls),
  all fixed from the HTML report; 3+ uncovered misses now stop the refresh. 3 OT shifts
  in 2024021158 clipped to the period end. Profiles re-exported: team 5-on-5 time +16-17
  min in 4 team-seasons, under 3 elsewhere. New CI test `tests/test_shift_checks.py`.
  Waiting on the owner's go for group 3. (`0612ad0`)
- PC: committed the 2026-11-16 refresh (that session hit the usage limit before committing):
  45 new games, Nov 10-15, 330 in 2026-27. Reran check_ingest (passed, 5,922 games, 0 parse
  warnings, 0 dropped shots) and the shot-table verify-only (checks 3, 8, 11, 12 all 0).
  report_test_to_date through Nov 15: log loss v1.4.1 0.22758, v1.4 0.22752, v1.3 0.22773,
  v1.2 0.22959; model tab and methods updated. CI for `ee514c6` passed (owner checked).
  (`1ccfa7a`)

## 2026-11-11

- PC: done for the day. Group 2 not started. Not yet seen: CI for `5784a23` (gh auth
  expired on the PC) and a full refresh with the new stop steps.
- PC: audit fixes group 1, problems stop the refresh (`5784a23`). Shot-table
  must-be-zero checks exit 1; new `ingest/check_ingest.py` in `refresh.sh` stops on
  missing games, goals that don't add up, or dropped shots, and prints parse warnings
  at the end; warnings counted per game in ingest_log (migration 004, backfilled: 0 in
  5,877 games); CI runs the actors and priors tests. Each stop tested by planting
  problems in a rolled-back transaction. Group 2 waits on the owner's go.
- PC: reran the read-only audit; identical to `b87e61d` apart from the timestamp.
- PC: read-only data audit (`b87e61d`): `diagnostics/check_data_audit.py`,
  `results/checks/data_audit.txt`. All OK except two small shift-chart issues: no shifts
  after the 1st OT in 15 playoff games (the API parser drops periods 5+), and 25
  regular-season team-games where the shift chart loses the goalie mid-period. Goals add
  up in all 5,877 games; strength sources disagree on 0.23% of shots; blocked shots carry
  the shooter's team; 30 re-downloaded games unchanged but for one penalty length.
  Nothing fixed; the owner picks.
- Cloud: the owner chose to slow down before building the simulator, so the pipeline
  is easy to explain end to end. Code-only audit in `docs/DATA_PIPELINE.md`: sources,
  every step with file references, guards (CI vs by hand), known data problems, 10
  gaps ranked, a reading list, and a read-only prompt for the PC data checks. Agreed
  simulator plan changes are saved under Next up; nothing built.
- PC: game simulator plan in `docs/SIMULATOR.md` (`563d24a`), waiting on the owner's OK.
  v0 is team-level (xG rates at 5-on-5, PP, PK and penalty rates, from earlier games,
  recency-weighted and pulled toward average, home ice), played out 10,000 times a game
  with NHL overtime and shootout rules. Picked on 2023-24 to 2025-26, tested once on
  2026-27 at 800 games against the home-win rate and a plain Elo. To size the test I ran a
  rough Elo against the home-win rate on game results, 2026-27 to date included (no
  simulator anything): per-game log loss gap SD 0.13-0.19; Elo's edge 0.018-0.026, except
  0.0019 in 2025-26. README step 4 now points to the plan.

## 2026-11-10

- Cloud: the owner picked the game simulator as what's next and stopped for the day
  before it started. The plan-first instructions and decisions are under Next up in
  `CLAUDE.md`; nothing built yet.
- PC: rink-by-rink shot location check (`40ec657`), report only (`diagnostics/check_rinks.py`,
  `results/checks/rinks.txt`, FINDINGS). Rinks do record distance a little differently
  (about ±1 ft, beyond chance; EDM and MTL closer, MIN and SEA farther, in both matched
  comparisons), but goals / xG against the same teams' other games shows nothing beyond
  chance, and the gaps' implied 5%-per-ft effect mostly doesn't appear. No fix suggested.
  Anaheim: more tip-ins logged, and logged closer; its other shots aren't closer.
- PC: ran `export/refresh.sh` (`e0c7a0f`): 83 new games (2026-27 now 285 games, through Nov 9), one
  shift chart from the HTML fallback, build checks clean. New report-only
  `model/report_test_to_date.py` rescores 2026-27 with every saved model into
  `results/test_to_date/`; the model tab, methods page and README now take their 2026-27
  numbers from it (23,378 shots, 1,797 goals vs 1,771.8 xG, AUC 0.780, log loss 0.2296 vs
  0.2295 for v1.4 and v1.3). v1.4's edge over v1.3 is gone and the copy says so. Nothing
  re-picked. Pages checked at 320, 375 and 1440px.
- PC: v1.4.1-fenwick is live (`17b1179`): v1.4's recipe refit on the stoppage-fixed table, 1692 trees,
  replacing v1.4 on principle. It reproduced the v1.5 baseline's late 2025-26 log loss
  (0.221075). 2026-27, reported only: log loss 0.22622 vs v1.4's 0.22618 on the same fixed
  shots (+0.00004, interval -0.00016 to +0.00024), 1,251 goals vs 1,253.5 xG. Rescored
  `shot_xg` (v1.2, v1.3, v1.4 rows kept), re-exported, no refresh of new games (data still
  through Oct 28). Model tab and methods: the whistle-leak section, the ~8% finishing section,
  and "doesn't know players yet" reworded now that it's permanent. Also corrected a stale
  period factor on the methods page (now x 1.0123). Pages checked at 320, 375 and 1440px: no
  errors, no sideways scrolling.

## 2026-11-04

- PC: end of day. The owner's answers are under "Next up" in CLAUDE.md: skill stays out
  of xG (model tab to explain the ~8% finishing story), v1.4.1 = leak-free refit replaces
  v1.4 (2026-27 reported only), then the rink-by-rink location check. None started.
- PC: tried the shooter prior (v1.5) and goalie prior (v1.6) against v1.4's recipe
  retrained on the fixed table (`978f1f3`). Neither won on late 2025-26 log loss
  (0.22107 baseline, 0.22110, 0.22123), so no model was saved and 2026-27 wasn't touched.
  New `features/build_priors_fenwick.py` (K and league mean from earlier games only),
  `tests/test_priors_fenwick.py`, `model/train_v1_5_fenwick.py`. Written up in FINDINGS;
  next step is the owner's call.
- PC: fixed the stoppage leak in `shot_features_fenwick` (`b258b73`). 170 shots had a
  stoppage caused by the shot as their previous event, all at 0 s, 97 goals; v1.4 gave them
  97.8 xG. `shot_prev_any` skips stoppages now; only those 170 rows changed (checked against
  the old rule built side by side). New build check 12; check 1 leaves them out of legacy
  parity. Penalty shots aren't affected and get no flag. Written up in `docs/FINDINGS.md`,
  whose plan now names v1.5 (shooter) and v1.6 (goalie). v1.4 not retrained or rescored.
- PC: v1.4-fenwick is live (`594c9c0`). Added to `model/score_fenwick.py` as the default, rescored every
  shot into `shot_xg` (v1.3 and v1.2 rows kept), re-exported the period page and profiles,
  and rewrote the model tab and methods page for v1.4. Checks before pushing: 2026-27 came
  out at 1,251 goals vs 1,252.4 xG (O/E 0.999) and tip-ins 0.899, the same as the test file;
  older seasons within 0.002 O/E of v1.3; the biggest team xGF% move was 0.7 points (VAN).
  The few shots that moved a lot are mostly empty-net shots and a quirk where a shot is
  logged in the same second as a stoppage (170 shots, 57% goals). The saved model had been
  pickled as `__main__.Calibrated`, so it was re-saved under its module (same predictions)
  and the trainer fixed. Pages checked at 320, 375 and 1440px: no errors, no sideways
  scrolling.

## 2026-11-03

- PC: the owner approved v1.4. Making it live is now first under "Next up" in CLAUDE.md;
  not done yet.
- PC: end of day. CLAUDE.md and this log checked; v1.4 trained and tested, not live,
  waiting on the owner.
- PC: trained v1.4-fenwick, not live. 50-try settings search on late 2025-26 log loss,
  xG never rises with distance (checked), calibration tried and dropped. Late 2025-26 log
  loss 0.22071 vs v1.3's 0.22100; one 2026-27 test 0.22565 vs 0.22587 (`933954b`).
  Nothing rescored or exported; making it live waits on the owner's call.
- PC: the profile pages' "About the xG here" note now names v1.3-fenwick, says it was
  retrained in November 2026 for the tip-in labelling change and still doesn't know who's
  shooting or who's in net. Red badge lightened to #ff8080 (5.04:1 contrast, was 4.54). Rank
  badges `92c4575`. Checked at 320, 375 and 1440px.
- PC: profile badges are now real ranks ("28th out of 32", "45th out of 212 forwards"),
  colored by third (green, blue, red), worked out in `export/profiles.py` and stored in
  every season row. Only qualifiers are ranked, teams included (the owner's call, since
  10-12 teams are under the special-teams minimums so far in 2026-27). One-line
  explanation on the team, player and methods pages. New rank tests in
  `tests/test_profile_metrics.py`; a Node cross-check of all 31,439 ranks against the page's
  own formatting found 0 mismatches. Checked at 320, 375 and 1440px.
- Cloud: profile stat cards now say "Better than league average" or "Worse than league
  average" in a green or red badge, instead of a small orange or blue "better"/"worse".
  It compares with the league average by any amount; it isn't a rank.
- PC: v1.3-fenwick. Recency weighting (half-life 1 season) beat the era flag on late
  2025-26, then only the winner was tested on 2026-27 (AUC 0.7832 vs v1.2's 0.7752, O/E 1.003,
  tip-ins 88 per 100 expected vs 78). Rescored every shot, re-exported the period page and
  profiles (`d246a89`).
- PC: rewrote the model tab and the methods page for v1.3: month-old-test warning, tip-in
  story, v1.3 vs v1.2 table with log loss, updated weak spots. Leaderboard got a Test
  season column and a correct header; v1.3 tagged `d246a89`. Checked at 320, 375 and
  1440px: no errors, no sideways scrolling.
- PC: copied everything from Claude's private PC notes into `CLAUDE.md` (house rules,
  locked decisions, model notes), so cloud sessions see it too.
- PC: period page xG now joins through `shot_features_fenwick`, so the dropped 'short'
  misses stay out (`ddb8fc8`). A cloud session made the same fix on a side branch, which
  was merged as PR #1 (`5883ab7`). Merging both copies joined the same tables twice in
  that query, which would have crashed the next refresh. Fixed back to the `ddb8fc8`
  version (`a0e2e79`).
- PC: tip-in check (`1fd4790`, `results/checks/tipins.txt`). Tip-in goals / xG fell from
  1.03 (2022-23) to 0.79 (2025-26), and 30 of 32 rinks logged more close tip-ins in
  2025-26. That looks like a league-wide labelling change.
- PC: proposed v1.3 (recent seasons weighted more, train on 2022-23 through 2025-26, test
  on 2026-27). Waiting on the owner.
- Cloud: added `CLAUDE.md` and this log, so any new session can pick up without resuming.

## 2026-11-02

- Dropped the 'short' misses from the shot table, plus two more drift checks (`58e9910`),
  with before and after output (`d691c2d`). Model not retrained.
- Team and player profile pages (`097ede8`): `export/profiles.py`,
  `export/profile_metrics.py`, `tests/test_profile_metrics.py` in CI, added to
  `export/refresh.sh`, cache headers in `netlify.toml`.

## 2026-10-30

- Simplified the site and explained every number (`21f6170`), casual everyday voice
  (`24915d0`), xG model tab first (`795a71b`).
- Rewrote the README for where the project is now (`7f8a25e`).
- Read-only shot drift checks for the model tune-up (`2392813`).

## 2026-10-29

- Period scoring page, v1.2-fenwick, in-season ingest (`a4a824b`).
- Site redesign: big tab navigation, color-coded results, orange and black theme
  (`0756f5d`, `0c026fa`).

## 2026-10-28

- Backfilled shifts, recovered 57 games from the HTML reports, added v1.1-fenwick
  (`ee4d088`).

## 2026-10-27

- Ingested the 2025-26 season, added the play-context actor keys migration with its checks,
  and parser updates and tests.

## Before 2026-10-27

- September to October 21: Fenwick feature builds, v1-fenwick, a calibration test in CI,
  the v2.3 rescore, the project dashboard and README work. See `git log`.
