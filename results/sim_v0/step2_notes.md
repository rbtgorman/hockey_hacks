# Simulator v0, step 2: notes to go with build_report.txt

Search run once, 2026-12-15 (192 settings, 39 minutes). 2026-27 not loaded. Nothing is
frozen: `selection.json` stays uncommitted, and the "frozen" date inside it is a
placeholder. Its `code_commit` (9a89e3b) is a site commit made while the search ran; the
`sim/` code is the same as at 05c7016, where the search started.

**Pick:** H 10, K5 5, Kst 5, keep 0.75. The five finalists are within 0.0005 log loss.

Against the three pass rules, on the build seasons (xG is in-sample here, which helps v0):

| Rule | Result | |
|---|---|---|
| Beats the home-win rate, whole range | 0.0196 better (0.0150 to 0.0246) | yes |
| Beats Elo | 0.0030 better (-0.0009 to 0.0068) | yes, but the range includes zero |
| Calibration range includes slope 1, intercept 0 | slope 1.285 (1.090 to 1.495), intercept -0.032 (-0.105 to 0.033) | **slope no**, intercept yes |

- v0's win chances are too bunched: its top tenth says 67.4% and wins 73.0%.
- H, K5 and Kst all landed on the lowest value tried. Lower K means trusting a team's own
  games more, which spreads the chances out, so the best setting may be below the grid.
- The edge on Elo is mostly 2025-26 (0.0083 better); 2023-24 is 0.0011 better and 2024-25
  is a tie (0.0002 worse).
- Overtime 17.2% predicted, 22.1% real; shootouts 6.4% vs 7.1%. v0 has no score effects.
- Goals a game 5.56 vs 5.74 (empty-net goals out of both). The 2nd period is most of it:
  1.82 vs 2.06.
- Power-play time 4.54 vs 4.66 minutes a team-game. 4-on-4 is 0.32 vs 0.76 because
  offsetting calls are left out of v0 on purpose.
- Third penalties: a third penalty with two already in the box waits in real games, and
  the engine drops it. That's 9 calls and 13.7 minutes in three seasons (0.0017 minutes a
  team-game).

## Second search, lower values (`search2/`, 2026-12-15)

144 settings on the same games with the same random numbers, 35 minutes, 2026-27 not
loaded, nothing frozen. `search2/selection.json` is uncommitted too. Code at 6f43840.

**Pick:** H 10, K5 1, Kst 2.5, keep 0.5.

| | First search | Second search |
|---|---|---|
| Log loss | 0.67053 | 0.66990 |
| Better than the home-win rate by | 0.0196 (0.0150 to 0.0246) | 0.0203 (0.0148 to 0.0260) |
| Better than Elo by | 0.0030 (-0.0009 to 0.0068) | 0.0037 (-0.0006 to 0.0079) |
| Calibration slope | 1.285 (1.090 to 1.495), misses 1 | 1.089 (0.921 to 1.264), includes 1 |
| Calibration intercept | -0.032 (-0.105 to 0.033) | 0.000 (-0.069 to 0.060) |
| Groups of ten inside their range | 9 | 10 |

- All three pass rules hold on the build seasons. The second pick's log loss is 0.0006
  better than the first's, give or take 0.0010, so the slope is the real reason to prefer it.
- K5 is on the edge again, at the lowest value that works. The surface is flat there
  (best at K5 1: 0.66997, at 2.5: 0.66966, at 1,000 simulations), so a third search
  wouldn't buy anything. keep 0.5 is this grid's edge; the first grid tried 0.25 and it
  was worse.
- By season the slope is 1.24, 1.07 and 0.92. 2024-25 is still a tie with Elo.
- Overtime (17.1% vs 22.1%), goals a game (5.55 vs 5.74) and power-play time (4.55 vs
  4.66) didn't change: those come from the engine, not the settings.
- Risk: xG is in-sample on these seasons, which could favor trusting a team's own games
  more than it should. Only 2026-27 can tell.

**How much rule 3 is worth here.** "All three pass rules hold" means something for rules 1
and 2. For rule 3 it's close to circular. K sets how hard ratings are pulled toward
average, and the calibration slope measures how spread out the chances are, so the slope
mostly follows the dial being searched: 1.285 at the first grid's pick, 0.73 in the smoke
test at the lowest values (which also had a shorter memory), and the second grid landed in
between. The search picked on log loss, not slope, but it was rerun lower because the slope
missed 1. So 1.089 is mostly the settings being solved for on these seasons, not evidence
that v0 is calibrated. Rule 3 becomes real evidence again on 2026-27.

**Frozen 2026-12-15** (owner's go): the second search's pick, in `selection.json`. One test,
on 2026-27 at 800 games, no re-picking.
