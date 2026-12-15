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
