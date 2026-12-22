# Game simulator plan

Status (2026-12-22): v0 is built (`sim/`) and its settings were frozen on 2026-12-15
(`results/sim_v0/selection.json`; the search is in `results/sim_v0/search2/`). On the
seasons it was built on, its log loss is 0.6699 against Elo's 0.6736, but the range on that
gap (-0.0079 to 0.0006) includes zero. Next is its one test, on 2026-27 after 800 games. The
goalie and shooter layers aren't built. The rest of this file is the plan as the owner OK'd
it on 2026-11-11, with the five changes from 2026-11-17 in it.

The idea: rate every team from its xG, play each game out many times with those
ratings, and count how often each team wins. Version 0 (v0) is team-level only. A goalie
layer and then a shooter layer come after it, and each stays only if it makes the game
predictions better.

## What goes into v0

Everything comes from games played **before** the game's date, regular season only.

**Team ratings**, each one a rate per 60 minutes of that kind of play:

| Rating | From |
|---|---|
| 5-on-5 attack | xG for at 5-on-5 |
| 5-on-5 defense | xG against at 5-on-5 |
| Power play | xG for on the power play |
| Penalty kill | xG against shorthanded |
| Draws power plays | power plays drawn per 60 |
| Gives up power plays | power plays given up per 60 |

- **xG** is v1.4.1 from `shot_xg`, joined through `shot_features_fenwick`, used as it is.
  Empty-net shots are left out (v0 has no empty nets).
- **Time at each strength** comes from the shift charts (skaters on the ice, second by
  second). That gives the per-60 denominators for 5-on-5, the power play and the penalty
  kill.
- **Power plays, not penalty calls:** a team is rated on the power plays it draws and
  gives up, counted from the shift charts (a stretch where one side has fewer skaters on
  the ice). Raw penalty calls would overcount: fighting majors and matching minors
  usually cancel out and change nothing on the ice. `plays_context` penalty events are
  used only to tell how long each power play is meant to last (minor 2, double minor 4,
  major 5 minutes).
- **Recent games count more:** each game's weight halves every H games back, and older
  seasons carry over the same way. H is picked (below).
- **Pulled toward the league average:** each rating gets K minutes of league-average play
  added before it's divided out, so a team with little history sits near average. One K
  for 5-on-5 rates and one for special teams and power plays drawn and given up, both
  picked.
- **Off-season pull:** between seasons, every team's ratings move part of the way back
  toward league average, like Elo's carry-over (rosters change over the summer). How far
  (the share kept) is one more setting, picked with H and the Ks.
- **Matchup:** a team's expected xG rate = league rate x (its attack / league) x (the
  opponent's defense / league), the same for power play against penalty kill.
- **Home ice:** one multiplier on the home team's xG rates and one on its power plays drawn,
  fit on games before the date (not picked by hand).
- **4-on-4 and 3-on-3** use the league rate for that strength, scaled by each team's
  5-on-5 attack and defense. Too little time to rate them on their own.

**Simulating a game** (10,000 times per game):

1. Three 20-minute periods. Both teams draw power plays at their matchup rates. The
   league's call rate depends on the penalized team's strength (even, on the power play,
   short-handed), from the same rolling window as the other league numbers: teams get
   called far less when they're already a player down (review 1a: about 1.08, 0.76 and
   0.35 x the overall rate), and one rate for every strength made too many 5-on-3s and
   4-on-4s. A team's "average team" power plays drawn and given up in a game use the
   same three rates, so the ratings and the engine count calls the same way. A minor
   lasts 2 minutes and ends early on a power-play goal; a double minor lasts 4 (two
   2-minute halves, and a goal ends only the half it's in); a major lasts 5 and doesn't
   end on a goal. Overlapping power plays give 5-on-3 or 4-on-4, at league goal rates
   scaled as above.
2. Goals arrive at the xG rate for whatever strength is on the ice (Poisson: xG becomes
   goals one for one, with no finishing skill).
3. Tied after 60: 5 minutes of 3-on-3, first goal wins. Still tied: a shootout, which the
   home team wins at the league's shootout home-win rate from earlier seasons.

**Outputs per game:** chance of a home win and an away win, each split into regulation,
overtime and shootout; goal totals (each team and combined, as a spread); goals by period.

## What v0 leaves out

On purpose, to keep v0 simple. Each one is a possible later step, not a promise:

- Score effects (trailing teams shoot more, leading teams sit back)
- Pulled goalies and empty-net goals (so goal totals will run a little low; checks compare
  totals without empty-net goals too)
- Which goalie starts, and shooter skill (the next two layers)
- Rest days, back-to-backs and travel
- Injuries, trades and lineup changes, beyond what shows up in recent games
- Who's on the ice within a game (lines, matchups, deployment)
- Playoffs (overtime there is full periods of 5-on-5 and there's no shootout)
- Team shootout skill (every shootout uses the league home rate)
- Anything that isn't xG and power plays: faceoffs, hits, and so on
- Strength of schedule: ratings aren't adjusted for the opponents a team has faced, so a
  team that's played weak teams looks a little better than it is
- A major and a minor on one player at the same time, when the other team has no major
  to cancel it: counted as a 5-minute power play, though the team is short up to 7
  minutes. 8 times in 2023-24 to 2025-26 (`results/checks/sim_scrums.txt`; owner,
  2026-11-25)
- Offsetting penalties (matching minors that cancel out, so neither team gets a power
  play). In real games they make most of the 4-on-4 time, about 0.76 min a game, while
  v0 makes only 0.3-0.4 min from overlapping power plays (owner, 2026-11-25)

## How it's tested

**Score:** log loss of the home team's win chance against what happened, over all
regular-season games. Lower is better. Every number gets a range from resampling games.

**Calibration:** sort games into ten groups by the home team's win chance and compare
predicted and actual wins in each, with resample ranges. Also checked: how often games go
to overtime and a shootout, and goal totals against real totals.

**Minutes at each strength:** simulated minutes per game at 5-on-5, on the power play and
on the penalty kill, per team and league-wide, compared with the shift charts. If the
simulator plays the wrong amount of special teams, the win chances are off even with good
ratings.

**Baselines,** held to the same before-the-date rule:

- **Home-win rate:** every game gets the league's home-win rate from earlier seasons.
- **Plain Elo:** win/loss only, with a home bonus and a pull back toward average between
  seasons. K, the home bonus and the carry-over are picked the same way and on the same
  seasons as the simulator's settings, so it's a fair fight. (The simulator gets the same
  kind of off-season pull.)

**Build and pick on 2023-24 to 2025-26** (3,936 games). 2022-23 is only history, so
the first games of 2023-24 have something to go on. A small grid over H, the two Ks and the off-season pull,
picked on combined log loss. One caveat: v1.4.1 learned from 2022-23 to 2025-26 shots,
so xG is in-sample in the build seasons and they'll flatter it a bit. That's why the test
has to be 2026-27.

**The one real test: 2026-27, once, at 800 regular-season games** (about 61% of the
1,312; it should get there around late January or early February). Why 800:

- In a rough check, the per-game log loss gap between a model and the home-win rate had a
  spread (standard deviation) of about 0.16 to 0.19. At 800 games that makes the range on
  the gap about ±0.012. Elo's edge over the home-win rate was about 0.02 in three of the
  four full seasons since 2022-23, so a real edge that size shows up clearly at 800 and not at 300.
- Ten calibration groups get about 80 games each.
- Waiting for the full season would push the decision past April for little extra
  precision (the range only shrinks to about ±0.010).

That rough check was game results only (a quick Elo against the home-win rate, 2022-23
to 2026-27 to date); nothing about the simulator has touched 2026-27. One honest warning
from it: in 2025-26 Elo barely beat the home-win rate (0.0019). Some seasons are hard to
call, and a narrow result is a real result.

**Passes if,** on those 800 games:

1. Its log loss beats the home-win rate, with the range on the gap entirely above zero;
2. Its log loss beats Elo (range reported either way);
3. Calibration is right overall: fit a line of what happened against the predicted win
   chance (on the log-odds scale). Its slope should be near 1 and its intercept near 0,
   and the resample range on each must include that value.

The ten calibration groups are still shown as the picture, but they're not a pass rule:
asking every one of ten groups to land inside its range fails a perfectly calibrated
model about 40% of the time, by luck alone.

If it fails, it stays off the site and the write-up says so. No re-picking on 2026-27.

## Steps, in order

1. **Build v0** in a new `sim/` folder: ratings, the game engine, the baselines and the
   scoring. Tests: ratings use only earlier games (leak test), and the engine follows the
   rules (overtime is 3-on-3 and sudden death, shootout only after a scoreless overtime, a
   power-play goal ends a minor).
2. **Pick v0's settings and Elo's** on 2023-24 to 2025-26. Report to the owner, with the
   settings frozen in `results/sim_v0/selection.json`.
3. **Test v0 on 2026-27** once it reaches 800 games. Report only.
4. **Goalie layer:** each starting goalie's goals saved above expected, from earlier games
   and pulled toward average, adjusts the xG against. The EDGE goalie save percentages are
   a sanity check on the goalie ratings, not an input. Kept only if game log loss improves
   on the build seasons.
5. **Shooter layer:** the same idea for the skaters in the lineup (goals minus xG, pulled
   hard toward average). Kept only if it improves on top of whatever step 4 kept.
   If the simulator ever projects player points, each simulated goal goes to a scorer
   and up to two assisters from the players on the ice, because linemates' points move
   together (FINDINGS "Linemates' points").
6. **Test the layers** once, on the rest of 2026-27 after the first 800 games: one test
   only, of the final version (v0 plus whichever layers steps 4 and 5 kept on the build
   seasons), against v0 on those same games. No separate test per layer, and if neither
   layer was kept there's nothing to test. Only what would be known when the site publishes a game's
   numbers can go in: starting goalies and lineups are often confirmed late, so the
   test uses the starter and lineup as they'd be known at publish time (for example,
   the likely starter from recent games), not who actually played.
7. **Site:** only after a passed test. Win chances, goal totals and per-period numbers for
   the period page, in plain words, with no betting language anywhere.
