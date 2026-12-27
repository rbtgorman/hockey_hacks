# Hockey Hacks

My personal NHL stats project. It pulls every game from the NHL's free public API into PostgreSQL, checks it for problems, rates every shot with an expected-goals (xG) model, and shows how teams do period by period, with the luck taken into account.

**Site:** [hockeyhacks.com](https://hockeyhacks.com). Every number on it is explained on the [How it works](https://hockeyhacks.com/methods) page.

[![The Hockey Hacks home page: a rink with a dot for every goal of 2026-27 so far](docs/home.jpg)](https://hockeyhacks.com)

What's on it: [how good the shot model is](https://hockeyhacks.com/model), [period scoring](https://hockeyhacks.com/periods), [every team and player](https://hockeyhacks.com/profiles), [any two teams side by side](https://hockeyhacks.com/matchup), and [whether linemates score together](https://hockeyhacks.com/linemates).

**Short on time?** Read the [one-page memo](https://hockeyhacks.com/finishers): ten players are scoring way more than their chances are worth, and it says which two I'd pay for, what could go wrong, and how I'll grade it after the season. There's also a [one-page PDF of the whole project](https://hockeyhacks.com/hockey-hacks-one-pager.pdf), no hockey needed.

## The whole thing in five steps

One main file for each step. If you read these five, you've read the project.

| Step | Main file | What it does |
|---|---|---|
| 1. Download | [`ingest/parser.py`](ingest/parser.py) | Turns the NHL's play-by-play into rows: every shot, and every play before one |
| 2. Check | [`ingest/check_ingest.py`](ingest/check_ingest.py) | Stops everything if a game's missing, the goals don't add up, or a shot got dropped |
| 3. Build | [`features/build_features_fenwick.py`](features/build_features_fenwick.py) | Makes one row per shot with the 17 things the model looks at, then checks nothing gives the answer away |
| 4. Train | [`model/train_v1_4_1_fenwick.py`](model/train_v1_4_1_fenwick.py) | Learns from four seasons and gets graded on a fifth. I'm rewriting it by hand as one file, `model/xg.py`, and that isn't finished yet. |
| 5. Publish | [`export/profiles.py`](export/profiles.py) | Writes the team and player files the site reads |

[`export/refresh.sh`](export/refresh.sh) runs steps 1 to 3, scores the new shots, and publishes them.

## What this is (and isn't, yet)

The long-term goal is real game projections, something like what the baseball sites do. Hockey makes that hard. MLB puts pitch-by-pitch tracking data out there for anyone, and each team plays 162 games. The NHL gives you play-by-play, with a location for every shot, but its player-tracking data (NHL EDGE) only comes out as summaries. And 84 games isn't much (it was 82 before 2026-27). For "2+ goals in the 1st period," a team needs about 356 games before its own record tells you as much as the league average does.

So I'm building it in order, and testing each piece before anything gets stacked on it:

1. **Get the data.** Done. 6,203 games (regular season and playoffs) from 2022-23 through December 26, 2026, and 529,204 unblocked shots.
2. **Figure out shot quality.** In progress. The xG model works. It doesn't know who shot or who was in net, on purpose, so goals minus xG means something.
3. **Size up teams fairly.** In progress. That's the [period scoring page](https://hockeyhacks.com/periods).
4. **Simulate games.** In progress ([docs/SIMULATOR.md](docs/SIMULATOR.md)). The first version, which rates teams only, is built in `sim/`, and its settings were locked in on December 15, 2026. On the three seasons used to pick those settings, it did a little better than plain Elo ratings (log loss 0.6699 vs. 0.6736, lower is better), but the gap is small enough that it could be luck. The real test is on 2026-27, once, after 800 games. Goalie and shooter skill come after that as separate layers (xG stays blind to them on purpose). Nothing goes on the site until it passes.

## Getting the data in, and catching problems

Every step is safe to rerun. During the season, the update checks itself as it goes, and if something looks off, it just stops, before anything gets scored or ends up on the site.

- **Where it comes from:** play-by-play, shift charts and box scores from the NHL's public API, loaded into PostgreSQL. Only finished games get loaded. Sometimes a game's shift chart comes back empty, so those get rebuilt from the NHL's HTML shift reports.
- **What stops it:** `export/refresh.sh` bails at the first step that fails, and three steps are there to fail on purpose:
  - `ingest/check_ingest.py` stops it if a game is missing, a download failed, the goals don't add up to the final score, or the parser dropped a shot. Every play the parser skips gets counted, so nothing disappears quietly.
  - `ingest/fix_shifts.py` stops it if the play-by-play has a goalie in net that neither shift source has on the ice.
  - `features/build_features_fenwick.py` runs 12 checks on the shot table, and four of them have to come back zero or the build stops: goals on missed shots, a label that gives the answer away, labels that only exist for some of the seasons, and a shot whose "play right before" is the stoppage it caused.
- **Tests on every push:** GitHub Actions runs the parser tests (on Python 3.10 and 3.12), the period and profile math, the calibration stats, the simulator's rules, and leak tests that make sure a later game can't change an earlier rating. None of it needs the database or the API.
- **What isn't checked yet:** that's written down too, with every check above, in [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md).

## How the model works

- **Shots:** every unblocked attempt (goals, saves and misses; analytics people call this Fenwick). Blocked shots and shootouts are out.
- **Model:** LightGBM (gradient-boosted trees, 1,692 small ones) on 17 inputs: distance, angle, where on the ice, shot type, strength (5-on-5, PP and so on), empty net, score, period and time left, what happened right before (the play, which team made it, how long ago and how far away), rebounds, rebounds off the post, and rushes. One rule is built in: with everything else the same, a shot from farther out never gets a higher xG.
- **Split:** always by season, never random. v1.4.1 learns from 2022-23 through 2025-26 and gets tested on 2026-27, which it never saw. Recent seasons count more: each season back counts half as much (2025-26 full, 2024-25 half, and so on), because the NHL started calling a lot more shots tip-ins in 2025-26. That beat the other fix, flagging which era a shot is from (v1.3). v1.4 then tried 50 combos of model settings. Both picks were made on the second half of 2025-26, so 2026-27 stayed untouched until the final test.
- **Leak check:** every run confirms the score changes within games. If final scores had leaked into the inputs, it wouldn't.

## Results

The latest versions, from [results/leaderboard.md](results/leaderboard.md):

| Version | What changed | Tested on | AUC | Biggest calibration gap | Goals ÷ predicted |
|---|---|---|---|---|---|
| v1-fenwick | First model on unblocked shots | 2024-25 | 0.7661 | 0.0130 | 1.031 |
| v1.1-fenwick | + rebounds off the post | 2025-26 | 0.7722 | 0.0084 | 0.985 |
| v1.2-fenwick | + which team made the play before the shot | 2025-26 | 0.7788 | 0.0038 | 0.980 |
| v1.3-fenwick | + 2025-26, recent seasons count more | 2026-27 so far | 0.7832 | 0.0075 | 1.003 |
| v1.4-fenwick | + tuned settings, xG never rises with distance | 2026-27 so far | 0.7834 | 0.0072 | 0.999 |
| **v1.4.1-fenwick** | **+ stoppage leak closed (170 shots)** | **2026-27 so far** | **0.7823** | **0.0087** | **0.998** |

Quick guide to the columns:
- **AUC** is how often a goal gets a higher xG than a shot that didn't go in. 0.5 is a coin flip.
- **Biggest calibration gap:** sort the shots into ten groups by xG. This is the largest difference between predicted and actual scoring in any group.
- **Goals ÷ predicted:** 1.00 is dead on. Over 1, more went in than the model called for.

AUC only compares within the same test season. The table shows each model's numbers from the day it was made, so the "2026-27 so far" rows only cover the start of the season.

Here are the same models on the same 50,073 shots, through December 26, 2026 (`results/test_to_date/`):

| Version | Log loss (lower is better) | AUC | Goals ÷ predicted | Tip-in goals per 100 expected |
|---|---|---|---|---|
| v1.2-fenwick | 0.2305 | 0.775 | 1.021 | 78 |
| v1.3-fenwick | 0.2288 | 0.781 | 1.023 | 88 |
| v1.4-fenwick | 0.2285 | 0.781 | 1.021 | 90 |
| **v1.4.1-fenwick** | **0.2285** | **0.781** | **1.018** | **90** |

v1.4.1 called for 3,759 goals and there were 3,828, so it's 69 short, about 2%. It's basically tied with v1.4. It replaced v1.4 on principle (the stoppage leak), not on score. v1.4's edge over v1.3 is tiny and has gone back and forth.

My older models that only used shots on goal (v1 through v2.3) are still in the leaderboard. The code for v2.1 to v2.3 is saved under the `full-history` tag.

## Stuff I learned the hard way

- **The way shots get recorded seems to have changed.** The shots-on-goal models all came in 7-8% short on goals in 2024-25. Goals per shot on goal went up, but goals per unblocked shot barely moved. That's what you'd see if some saves were getting written down as misses, which [David Johnson at Hockey Analysis](https://hockeyanalysis.com/2025/03/21/are-changes-in-nhl-shot-data-tracking-hiding-that-teams-are-getting-better-at-defending/) thinks puck tracking might be doing. Switching to unblocked shots cut the miss to 3%.
- **A leak can look like a win.** One shooter-skill version (v2.2) mixed validation-season results into its inputs. Of the three shots-on-goal versions, it had the best validation score and the worst test score.
- **Silent bugs are the worst bugs:**
  - Assuming which way the rink faced put about 28% of shots more than 100 feet from the net.
  - Treating shifts as closed on both ends put impossible numbers of players on the ice.
  - A missing shot type was coded "unknown", and "unknown" only ever showed up on goals, so it gave the answer away.

The full write-up is in [docs/FINDINGS.md](docs/FINDINGS.md).

## What's in here

| Folder | What it does |
|---|---|
| `ingest/` | Pulls play-by-play, shifts and box scores from `api-web.nhle.com` and `api.nhle.com` into PostgreSQL. Only finished games get loaded. |
| `db/` | Schemas, migrations and SQL checks |
| `diagnostics/` | One-off checks (shot drift, tip-ins, rinks, on-ice counts and more). What they found is in `results/checks/`. |
| `features/` | Builds the shot tables and the shooter and goalie skill estimates |
| `model/` | Trains each version and saves every shot's xG to `shot_xg` |
| `sim/` | The game simulator (first version built, waiting on its one real test) |
| `export/` | Builds the data for the site's pages in `site/data/` |
| `site/` | The Netlify site: plain HTML, no build step |
| `results/` | Metrics, logs and calibration plots for every version |
| `tests/` | Script-style tests, and GitHub Actions runs them on every push. Run them yourself with `python tests/test_period_math.py` and so on, not pytest. |

The whole path from the NHL's API to the site, with every check along the way and what isn't checked yet, is in [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md).

## Running it

You need Python 3.10+ and PostgreSQL. Run everything from the repo's main folder. Copy `.env.example` to `.env`, fill in your database login, and then one command does the whole thing:

```bash
./setup.sh
```

It stops at the first step that fails, and you can run it again. Here's what it does, if you'd rather go step by step:

**1. Install, and set up the database.** All three SQL files have to go in before the download. `hockeyviz` is the database name in `.env.example`.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
createdb hockeyviz
psql -v ON_ERROR_STOP=1 -d hockeyviz -f db/schema.sql -f db/schema_stage_a.sql -f db/migrations/002_plays_context_actors.sql
```

**2. Download the games, then fix and check them.** This is thousands of games, so it takes a while. If it stops, run it again and it picks up where it left off.

```bash
.venv/bin/python -m ingest.run --seasons all
.venv/bin/python -m ingest.run_stage_a --seasons all
.venv/bin/python -m ingest.run_shifts_html
.venv/bin/python -m ingest.fix_shifts
.venv/bin/python -m ingest.check_ingest
```

**3. Build the shot tables.** The first one is the old shots-on-goal table. The second one checks itself against it, so you need both.

```bash
.venv/bin/python -m features.build_features
.venv/bin/python -m features.build_features_fenwick
```

**4. Train the models, in order.** Saved models aren't in the repo, and each version gets compared with the one before it, so you have to build the whole chain to get to v1.4.1. This rewrites the files in `results/` with your numbers. The last step stops on purpose if it can't match the numbers I got, which can happen if the NHL has corrected old games or your package versions are different.

```bash
.venv/bin/python -m model.train_v1_fenwick
.venv/bin/python -m model.train_v1_1_fenwick
.venv/bin/python -m model.train_v1_2_fenwick
.venv/bin/python -m model.train_v1_3_fenwick
.venv/bin/python -m model.train_v1_4_fenwick --stage final
.venv/bin/python -m model.train_v1_4_1_fenwick
```

**5. Score every shot and build the site's data.**

```bash
.venv/bin/python -m model.score_fenwick
.venv/bin/python -m export.period_tables
.venv/bin/python -m export.profiles
.venv/bin/python -m export.team_board
.venv/bin/python -m export.goal_map
.venv/bin/python -m export.linemates
```

During the season, `export/refresh.sh` runs the whole update for the current season. Then commit `site/data/` and push to update the site.

## What's next

- **The simulator's one test:** 2026-27, once 800 games are in, with the settings already locked.
- **Done lately:** the 'short' misses are out, the tip-in drop is explained (the NHL calls more shots tip-ins since 2025-26), the settings search and distance rule are in (v1.4), and the stoppage leak is closed (v1.4.1). Rinks were checked for recording shots differently: a few log shots about 1 ft closer or farther than the same teams' other games, but goals ÷ xG at those rinks doesn't move the way it would if that were scorekeeping, so the model stays as is ([write-up](docs/FINDINGS.md)).
- **Shooters and goalies stay out of xG on purpose,** so goals minus xG and goals saved above expected mean something. Their skill comes in later as its own layer, for the game simulator.
- **Keep the test clean.** 2025-26 has been looked at a lot now, so 2026-27 only gets used to report how the models are doing, never to pick between them.

## Credits

Data from the NHL's public API. Not affiliated with the NHL. The period stats follow the period charts at Otto's Hockey Portal (@PsuOtto).

MIT license.
