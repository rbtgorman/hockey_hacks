# Hockey Hacks: findings

State of `main` at 40aa2f6 (2026-09-21). Hockey Hacks is a personal NHL expected-goals (xG) model, meant to feed a Monte Carlo game simulator that isn't built yet. Data: 4,198 games, 2022-23 to 2024-25 including playoffs, split by season only: train 2022-23, validate 2023-24, test 2024-25. O/E is observed ÷ expected goals. [not in repo] marks query output that isn't committed yet.

## Summary

- Every model trained on shots on goal (SOG) under-predicted 2024-25. The best, v2.3, had test O/E 1.070: 7% more goals than predicted.
- Scoring didn't rise: league goals per team-game fell from 3.14 to 3.01. What changed is what counts as a shot on goal. From 2023-24, many pucks a goalie stops on their way wide are recorded as missed shots ([Johnson 2025][johnson]). Here, the missed share of unblocked attempts rose from .281 to .338 [not in repo].
- Switching the target population to unblocked attempts cut the 2024-25 level miss from 7.0% to 1.4–3.1% (test O/E 1.014 and 1.031 in two v1-fenwick runs). A save relabelled as a miss is still an unblocked attempt, so the relabel doesn't change this population.
- **That headline was provisional; settled 2026-11-02.** 'short' misses, a label that starts in 2023-24, were still in val and test. They're out of the shot table now (`71a1a15`; see "'short' misses" under Open questions, now resolved).
- Three problems in my own pipeline were fixed along the way: a label leak, a units bug that all but disabled prior shrinkage, and a validation leak from season-pooled priors. No model reaches the 0.78 AUC target.

## The data problem

League goals per team-game fell 3.14 → 3.08 → 3.01 ([Hockey-Reference][hr]). The ingest matches league totals (parentheses below), so neither more scoring nor a counting error explains the miss.

| c4 filters | 2022-23 | 2023-24 | 2024-25 |
|---|---|---|---|
| SOG per team-game (Hockey-Reference) | 31.08 (31.1) | 30.12 (30.1) | 28.08 (28.1) |
| Missed share of unblocked attempts | .281 | .307 | .338 |
| Goals per SOG (1 − league sv%) | .0958 (.096) | .0966 (.097) | .1001 (.100) |
| Goals per unblocked attempt | .0689 | [NEED: 2023-24 value] | .0663 |
| Goals per unblocked attempt, <20 ft | .1232 | .1240 | .1222 |

*Values from `db/checks/c4_shot_regime_by_season.sql` [not in repo]; parentheses from Hockey-Reference. Filters: regular season only, no shootout, no empty net. Failed bank attempts and 'short' misses are kept. The Fenwick table's filters differ, so its goal rates don't compare with these.*

[Johnson (2025)][johnson] reports the mechanism. Puck tracking lets the NHL tell that some stopped pucks would have gone wide, so they are "now being classified as missed shots, even though the goalie stopped the puck." Crease shots missing the net went from 10.5% (2021-22) to 21.1% (2024-25). Fewer saves recorded means the same goals over fewer shots on goal. Goals per SOG rises without better shooting, and a model trained on the old ratio under-predicts.

- The missed share rose in every distance band [not in repo].
- Inside 20 ft, goals per SOG rose .1674 → .1823 [not in repo] while goals per unblocked attempt held. In the Fenwick table, which drops failed bank attempts, the rate is 12.32 / 12.40 / 12.36% (`results/build_features_fenwick.log`, check 4).
- Goals per SOG rose 6–9% from 2022-23 to 2024-25 in every band under 60 ft (`features/build_features_fenwick.py` docstring).
- Overall goals per unblocked attempt fell 3.8% only because attempts moved farther out [not in repo]. 60+ ft attempts (regular season, no empty net) went 10,476 → 13,519 → 14,294 (check 4).
- Applying 2022-23 per-band conversion rates to the later seasons' shot mixes predicts goals within 1% on unblocked attempts (−1.0% / −0.3%). On SOG it misses by +2.8% / +8.2% [not in repo; no committed query].

## Results

O/E compares across the two tables, because both models predict the same season's goals. Every other metric compares only within its own table.

**Shots on goal** (`shot_features`, frozen so v1–v2.3 reproduce): 252,450 shots, including regular-season shootout attempts (about 0.6%). Goal rate is 10.25 / 10.33 / 10.83% for train / val / test (`results/leaderboard.md`).

| Model, test 2024-25 | AUC | Max calibration gap |
|---|---|---|
| v1 | 0.7705 | 0.0244 |
| v2.2 | 0.7666 | 0.0188 |
| v2.3 before priors fix | 0.7706 | 0.0178 |
| v2.3 | 0.7707 | 0.0167 |

v2.3's test O/E of 1.070 exists only as a fixed reference line printed by `model/train_v1_fenwick.py`, because `results/v2_3/metrics.json` predates the O/E field.

**Unblocked attempts** (`shot_features_fenwick`, from `features/build_features_fenwick.py`): 364,074 goals, SOG and missed shots, empty net included. Goal rate is 7.21 / 7.01 / 7.06%. Removed:
- shootout attempts;
- 'teammate-blocked' (from 2023-24; 7,738 matched) and 'failed-bank-attempt' (from 2024-25). Both exist in only part of the window, and both are also dropped from every previous-event lookup.

| v1-fenwick | AUC | O/E | Slope | Max gap |
|---|---|---|---|---|
| Val, current | 0.7713 | 1.015 | 1.028 | 0.0090 |
| Test, current | 0.7661 | 1.031 | 0.986 | 0.0130 |
| Val, pre-merge | 0.7739 | 1.019 | 1.006 | 0.0075 |
| Test, pre-merge | 0.7677 | 1.014 | 0.960 | 0.0138 |

The current run is from 2026-09-21, commit 2ee3bdd (`results/v1-fenwick/metrics.json`). Its test PR-AUC is 0.2438, log loss 0.2208, and Brier 0.0596, against 0.0656 for a constant base-rate forecast. The pre-merge run is from 2026-09-16 (`results/v1_fenwick_train.log`).

Merging wrist and snap into one type cost ranking on both splits and moved test O/E from 1.014 to 1.031. Test slope and max gap improved; val's slipped. One untested reading: before the merge, relabelled wrist shots picked up snap's higher learned conversion, which offset part of the under-prediction. 1.031 is the current figure.

## What worked

- **Changing the population instead of patching the output.** The legacy table stays frozen, so earlier results still reproduce.
- **Eight checks run on every build** (`results/build_features_fenwick.log`). They include:
  - parity with the legacy table on shared rows;
  - regular-season shootout attempts as the only missing legacy rows (548 / 498 / 425);
  - no missed shot scored as a goal;
  - check 8, which flags any shot_type, strength_state or last_event_type value that is always a goal (n ≥ 10) or never one (n ≥ 200). It returns 0 rows.

  Checks 5 and 6 raise open issues (below).
- **Closing a label leak.** The legacy table codes a missing shot type as 'unknown', and 'unknown' appears only on goals, a 100% goal rate every season (`features/build_features_fenwick.py` docstring; 17 / 10 / 20 rows [not in repo]). v1–v2.3 trained with it. The Fenwick table keeps those rows and folds 'unknown' into 'wrist-snap', the most common type. Left NULL it would still leak, because LightGBM learns a direction for missing values.
- **Closing a stoppage leak (2026-11-04).** Through v1.4 the previous-event lookup could pick a stoppage logged in the same second as the shot, just before it. Play only restarts with a faceoff, so a stoppage with no faceoff between it and the shot was caused by the shot.
  - 170 shots, 2022-23 to 2026-27 to date: every one at a 0-second gap (none at any longer gap), 97 goals (57%, against about 7% for all attempts). Stoppage reasons: video review 41 (all goals), goalie stopped it 34, referee or linesman 27 (all goals), icing 16 (a missed shot that ices it), goal-interference challenges 14 (all goals), puck frozen 9, puck in netting 8, timeouts 8, other 13.
  - v1.4 learned it: on those 170 shots it predicted 97.8 xG. Scored on the fixed table, the same model gives them 26.8.
  - Penalty shots are a different case and need no flag: they follow a 'penalty' event with typeCode 'PS', never a stoppage, and keep last_event_type 'penalty' (171 of the 172 'penalty' rows; 49 goals, 29%).
  - Fix: `shot_prev_any` skips stoppages. A stoppage followed by a faceoff is never the latest event anyway, so this skips exactly the ones with no faceoff before the shot. Built side by side, the old and new tables differ on those 170 rows only. They now take the play before the stoppage (89 a previous shot, 30 a faceoff, 19 a block). Check 12 confirms none is left; check 1 leaves them out of the legacy parity, since the frozen legacy table keeps the old rule.
  - v1.4.1-fenwick (2026-11-10) is that baseline made live: v1.4's recipe refit on the fixed table, 1,692 trees, replacing v1.4 on principle. 2026-27, reported only: log loss 0.22622 vs. 0.22618 for v1.4 on the same fixed shots (difference +0.00004, 95% interval -0.00016 to +0.00024), AUC 0.7823 both, O/E 0.998 vs. 1.001. Both are above v1.4's earlier 0.22565 because that figure had the leak in it (`model/train_v1_4_1_fenwick.py`, `results/v1_4_1-fenwick/`).
  - v1.4 isn't retrained for it; the fix goes into v1.5's baseline. The next `export/refresh.sh` rescores with v1.4 on the fixed table: 2026-27 O/E 0.999 → 1.001, other seasons up 0.001-0.003.
- **Checking rinks for scorekeeping (2026-11-10). No rink effect that reaches xG, so no fix.** `diagnostics/check_rinks.py`, output `results/checks/rinks.txt`. Report only; data, features and model untouched.
  - Setup: rinks are the games table's `venue` (31 to 32 per season with 20+ games; outdoor and overseas games left out as rinks but kept as "other games"), regular season 2022-23 to 2025-26, each season on its own, empty-net shots out, xG from v1.4.1. Each rink is compared like with like: (A) every team that shot there against its own shots in its other games that season, weighted by its shots at the rink, and (B) the same for the defending teams, so a home goalie or a home team's defensive style isn't blamed on the rink. Ranges are 95% from 1,000 resamples of the season's games (all games together, so the comparison side moves too). Renamed rinks (CAR, FLA, MIN, PHI, TBL) are linked across seasons by home team.
  - Recorded distance does differ by rink more than chance. The variance of gap ÷ its spread runs 1.7 to 3.0 by season (1 would be no effect), and 11 of 31 rinks have the same sign in all four seasons (about 4 by chance). But the gaps are small (pooled within ±1.3 ft), and for most of those rinks A and B disagree (Anaheim −1.0 ft in A, +0.6 in B; Chicago −0.8 / +0.6; Calgary −0.7 / +0.5), which points at the home team's style, not the scorer.
  - Four rinks have a pooled gap that clears zero the same way in A and B: Edmonton −1.3 ft, Montreal −1.0 / −0.5, Minnesota +1.1 and Seattle +0.8 / +1.1.
  - Goals / xG doesn't follow. Against matched games, no rink's goals / xG clears 1 in both A and B in any season, and its spread across rinks is what chance gives (variance 0.8 to 1.3). A 1 ft shift moves v1.4.1's total xG by about 5% (+6.0% closer, −4.3% farther, distance alone moved), so if the gaps were scorekeeping, Edmonton should run at about 0.94 and Minnesota at about 1.06. Pooled, they run at 0.998 / 0.989 (Edmonton, A / B) and 0.994 / 1.019 (Minnesota); Seattle 1.010 / 1.036 against an implied 1.05-1.07, Montreal 0.965 / 1.016 against 0.96-0.97. The ranges are about ±0.07 and every one still reaches its implied value, so no single rink rules scorekeeping out. Taken together they lean the other way: six of the eight rink-and-comparison pairs sit closer to 1 than to the implied value (Seattle B and Montreal A are the exceptions), and on a rough simple average about a fifth of the implied effect shows up. At Edmonton a fifth would be about 1% of xG.
  - So the best reading is that these rinks really do see shots from a little closer or farther out (home team, opponents' habits there, ice and boards), and xG already prices those shots right. Not worth a model change: any rink adjustment would be picked on late 2025-26 log loss, and there's nothing in goals / xG for it to gain.
  - Anaheim's extra close tip-ins are a tip-in habit, not a wider close-shot pattern. Honda Center logs more tip-ins (+3.4 to +4.3 points of all attempts in A, +2.7 to +3.5 in B, every season) and records them closer: within 10 ft +16 to +18 points in 2022-23 to 2024-25 (A), shrinking to +9 (A) and +4 (B, range crosses 0) in 2025-26, when the league started calling more close shots tip-ins. Its other shots are not closer: within 10 ft −0.3 to −1.7 points (A), −1.0 to −3.0 (B). Tip-in goals / xG there doesn't lean one way (0.79 to 1.37 by season and comparison, ranges about ±0.4), and all-shot goals / xG at Honda is 0.93 to 1.11 with ranges across 1.
  - Raw rink goals / xG (not matched) does spread more than chance in 2022-23 (6 rinks clear, variance 1.6) but not once matched, so that's the teams who play there, not the rink.
- **Merging a drifting label.** Snap's share of wrist + snap went 22.6% → 20.4% → 29.9%, with snap attempts up 44% in 2024-25. Wrist + snap held at 68.3 / 68.6 / 69.1% of attempts. The merged 'wrist-snap' converts 6.75 / 6.56 / 6.58% (docstring; build log checks 6–7).
- **Fixing prior shrinkage.** Priors are Beta-Binomial empirical Bayes: w × own rate + (1 − w) × league mean, with w = n / (n + K).
  - The bug: recency weights of 5/4/3 made weighted shots about 4.49× raw shots, while K was fit on raw counts. The posterior claimed about 4.5× the evidence that existed, so shrinkage barely fired.
  - The fix: dividing by W_MAX = 5 fixes the units and leaves the point estimate unchanged. The goalie builder has the same fix.
  - The effect: mean self-weight fell 0.77 → 0.49 at 5v5, 0.46 → 0.18 on the PP and 0.28 → 0.08 on the PK (`features/build_priors_expanding.py`, `results/prepatch/`).
- **Expanding-window priors and a leakage guard.** v2.3 resolves priors per player per game date from a trailing two-year window, so no shot is scored with information from its own date or later. Every training run confirms that score_diff varies within games (4,181 of 4,198, 99.6%). Leaked final scores would make it constant (`results/v1_fenwick_train.log`).

## What didn't, and what it taught

- **Season-pooled priors.** v2.2 pooled priors over train and val.
  - Of v1, v2.2 and v2.3, it had the best validation AUC (0.7875) and the worst test AUC (0.7666).
  - Its val-to-test drop was 0.0209, against 0.0075 for v1 and 0.0074 for v2.3 (`results/{v1,v2_2,v2_3}/metrics.json`).
  - Its priors contained validation outcomes, so the leak looked like success.
  - Earlier, v2 (pooled over all three seasons, test AUC 0.7620, `README.md` at 40aa2f6) and v2.1 (0.7615 [not in repo]) also finished below v1. No cause was recorded.
- **Shooter and goalie priors, v1.5 and v1.6 (2026-11-04).** Neither beat the baseline, so there is no v1.5 or v1.6 model and 2026-27 wasn't touched.
  - Setup: the baseline is v1.4's 17 features, frozen settings, recency weights and distance constraint, retrained on the stoppage-fixed table. v1.5 adds `shooter_prior`, v1.6 adds `goalie_prior` on top. Each early-stopped on late 2025-26 log loss (`model/train_v1_5_fenwick.py`, `results/v1_5_fenwick_select.log`, `results/v1_5-fenwick/`).
  - Priors (`features/build_priors_fenwick.py`): the old builders' 2-year window, 1/0.8/0.6 season weights and method-of-moments K on raw counts, but K and the league mean are refit each date from earlier games only. The old builders fit them on every season, test included. `tests/test_priors_fenwick.py` flips or deletes a later date's games and checks every earlier prior is unchanged. Goalies follow the plan: zone only, unblocked attempts, standardized for strength mix (synthetic test: an average goalie facing 70% power plays lets in 0.101 per shot against a league 0.084, and comes out at 0.985). Stored as a ratio to the league average; no history = 1.0.
  - Log loss on late 2025-26 (58,797 attempts): baseline 0.22107, v1.5 0.22110, v1.6 0.22123. AUC 0.7865 / 0.7864 / 0.7857. Shooter prior +0.00003 (95% interval −0.00024 to +0.00030, by resampling games); goalie prior +0.00013 (−0.00008 to +0.00032). The noise is about as big as any gain a prior could plausibly make.
  - What they do change: calibration across players. By fifths of shooter prior, the baseline's goals / xG runs 1.010, 0.927, 0.932, 0.968, 1.077 (top shooters under-predicted by 8%); v1.5 flattens it to 0.96-0.99. By goalie prior fifths, the baseline's worst goalies run at 1.072 and v1.6 brings that to 1.004. The model moves xG the right way for good shooters and weak goalies, but log loss doesn't reward it.
  - Size: shooter K is about 120 at 5v5 and 140-300 on the PP; PK always falls back to K = 100 (nobody reaches 200 PK attempts). Goalie K runs about 800 (mid), 1,700 (high) and 1,600 (low), so goalie priors are tight: 10th-90th percentile about 0.92-1.07.
  - Likely reason for the shooter result: a goal rate per attempt mostly says where a player shoots from (net-front forwards vs point defencemen), and the model already knows the location. A finishing prior (goals / xG) would measure skill beyond location; that wasn't tried.
  - Side finding: the baseline's 0.22107 is worse than v1.4's selection 0.22071 because of the leak. The 17 leaked shots in late 2025-26 (16 goals, baseline xG 4.2) add 0.00050; without them the baseline is at 0.22064.
  - Not done: the EDGE goalie comparison from the plan.
- **A constant rescale.** ×1.082 on pre-patch SOG v2.3 closed the mean miss but widened the max gap from 0.0178 to 0.0206, because the top deciles were already calibrated (`README.md` at 40aa2f6). The miss wasn't uniform, so a level fix couldn't work.
- **Priors for ranking.** The shooter prior added +0.0002 test AUC (v2.3 0.7707 vs v1 0.7705). A rough ceiling puts even perfectly known shooter and goalie talent at about 0.777 AUC [not in repo; NEED: ceiling inputs and where the calculation lives]. Priors serve calibration and simulator realism, not discrimination.
- **Gain importance.** By gain, seconds_since_last_event ranks 4th and distance_from_last_event_ft 5th (`results/v1_fenwick_train.log`). Permutation on test drops AUC by 0.0029 for the first and by zero or less for the second, against 0.1815 for distance (`results/v1-fenwick/perm_importance.csv`). Gain overstates sequence features.

## Linemates' points (2026-11-17)

Read-only side question, separate from xG and the simulator: when two teammates spend more of a game on the ice together, how much more often do they both get a point? `diagnostics/check_linemate_points.py`, output `results/checks/linemate_points.txt` (fixed random seed; two runs printed identical output). Nothing in the tables, model or site changed.

- **Setup.** Every two skaters on the same team in the same regular-season game, 2022-23 to 2025-26 (1.6 million pair-games). A point is a goal or either assist, shootout goals left out. Time together comes from the shift charts (start < t <= end). A pair's *link* is time together ÷ time either of them was on the ice, so 0% means never out together and 100% means always together. Pair-games are grouped into five link bins (0-10, 10-25, 25-40, 40-55, 55-100%). 5-on-5 and power play are done separately, using only the time and points at that strength. Checks passed: five stars' season goals and assists match NHL.com exactly (McDavid 2022-23: 64 + 89 = 153), and no pair's time together is ever more than either player's ice time.
- **What lift means.** Take a pair's own point rates over their games together that season, say 50% and 40%. If the two had nothing to do with each other, they'd both get a point in 50% × 40% = 20% of games. Lift = how often they really both did ÷ that. 1.0 means no link; 1.5 means 50% more games with both than their own scoring explains. Because each pair is compared with itself, a good line can't fake a link just by scoring a lot. **Phi** is the plain correlation between "A got a point" and "B got a point", from −1 to 1. It isn't adjusted for talent, so it's a rougher measure.
- **Yes, linemates' points move together, and more so the more time they share.** All strengths, lift goes 1.03 → 1.15 → 1.22 → 1.35 → 1.55 across the five bins (phi 0.06 → 0.43). At 5-on-5 it's 1.05 → 2.14: pairs who are together for most of their 5-on-5 time both get a point about twice as often as their own scoring would explain (2.14, range 2.11-2.18). Ranges are about ±0.02 to ±0.04 in the big bins.
- **The power play is where the link is strongest, and where it turns negative.** On the same unit (55-100% link) lift is 2.75 (2.67-2.82). Pairs who rarely share power-play time (0-10%) come in at 0.73 (0.66-0.80), *below* 1: a power-play point for one usually means the other was on the bench, because they're on different units competing for the same minutes.
- **Why: mostly the same goals.** Of the games where both got a point, the share where they were both on one goal climbs from 11% (0-10% link) to 80% (55-100%) at all strengths, 88% at 5-on-5 and 90% on the power play. So it's not "good nights for the whole team": they were both in on the same goal, one scoring and the other assisting, or both assisting (reworded 2026-12-21; it used to say one was setting up the other, but the count includes goals where both assisted).
- **By position** (corrected 2026-12-21; this used to say the two forward groups look alike and that defense pairs show it only from 40% link, which doesn't fit the 5-on-5 table).
  - *Forward-forward vs forward-defense, 5-on-5:* forward-defense is higher in the middle bins (1.28, 1.41, 1.58 at 10-25, 25-40 and 40-55% link, against 1.04, 1.12, 1.40; no ranges overlap), and regular forward pairs are the highest of all (2.19, range 2.15-2.23). Forward-defense pairs are rarely together 55%+ (1,620 pair-games against 97,939), so their 1.56 there (1.35-1.80) comes from a small group. All bins together they're close: 1.24 and 1.27.
  - *All strengths:* forward-defense is higher at 10-40% link (1.17 and 1.27 against 1.09 and 1.06), forward pairs from 40% (1.39 and 1.57 against 1.28 and 1.15, the last from 1,235 forward-defense pair-games). *Power play, same unit:* 2.69 (2.61-2.77) and 2.81 (2.72-2.90).
  - Forward pairs with 10-40% link hardly show it (1.06-1.09 at all strengths; at 5-on-5 the 10-25% bin is inside the noise). Those are probably forwards on different lines who overlap on the power play or in line changes.
  - *Defense pairs:* at 5-on-5 they're above chance from 25% link (1.33, range 1.15-1.52; then 1.34) and strongest as a regular pair (1.84, 1.77-1.92). At all strengths it takes 40%+ (1.26 and 1.55); below that, lifts sit inside the noise.
  - Forward-defense pairs who barely share ice (0-10%) are at 0.98 at all strengths, inside the noise.
- **Pairs with 20+ games together give the same answer.** Pairs with few games together pull lift toward 1 (their own rates come from those same few games). Keeping only pair-seasons with 20+ games together (88% of the pair-games) changes almost nothing: all strengths 1.03 → 1.54, 5-on-5 1.05 → 2.13, power play 0.73 → 2.73, every bin within 0.03 of the full table except the tiny defense-defense power-play cells. The two agree, so either can be quoted. If they ever differ, trust the 20+ version, since dropping the short pairs takes out the pull toward 1 and loses little data.
- **2026-27 agreed as of the 2026-11-17 run** (330 games, through Nov 15; a dated record, current numbers are on [the page](https://hockeyhacks.netlify.app/linemates.html#season) and in `site/data/linemates.json`): all strengths 1.01 → 1.47, 5-on-5 1.01 → 2.04, power play 0.77 → 2.23. Same shape, a little lower at the top; the bottom bins are inside the noise this early. The power-play top bin (range 2.03-2.43) sits under the build seasons' (2.67-2.82), maybe because units get shuffled early in a season; it's worth another look once the season fills in.
- **Lifts climb during a season** (2026-12-21, `diagnostics/check_linemates_early.py`, `results/checks/linemates_early.txt`). A pair's own rates come from the games being tested, so few games together pulls lift toward 1. Cut off after 584 games, the four finished seasons' same-unit power-play lift is 2.34, 2.57, 2.72 and 2.59, against 2.61, 2.77, 2.86 and 2.78 by the end; 5-on-5 is 2.10-2.17 against 2.11-2.18. So 2026-27's 2.46 through Dec 20 is where a season usually is by then, even though its range (2.28-2.65) is under the four seasons' 2.75. In a season's first 100 games even 5-on-5 is well short (1.76-2.00). So the page now compares this season with the four seasons' first N games each, N = this season's count, pooled, with each pair's rates from those games only (owner, same day; `results/checks/linemates_same_point.json`, every N from 1 to 1,312, the last one exactly the full-season numbers). At 584 games that's 2.13 at 5-on-5 and 2.53 on the power play, both inside 2026-27's ranges.
- **Surprise: the most-used pairs have modest lifts** (1.09 to 1.54: Connor + Scheifele 1.27, MacKinnon + Rantanen 1.13, Kucherov + Point 1.09 and 1.16), and one season of one pair is too little to pin it down: 8 of the 10 ranges include 1 (Connor + Scheifele 2025-26 clears it, 1.06-1.49; Crosby + Guentzel just touches it, 1.00-1.53). That's a ceiling, not a weak link. When both players get a point in 70-85% of games, "both" can't run much above "rate × rate"; MacKinnon (84%) and Rantanen (72%) could reach at most 1.19. Their same-goal shares are 81-93%.
- **How the ranges work.** Games are resampled 1,000 times (fixed seed), with each pair's own rates held at their full-data values, so a resample only changes which games count. A first version worked the rates out again inside each resample. Repeated games nudged "expected" up, which pushed the ranges below the estimates (2.14 with a range of 2.07-2.14). Fixing the rates puts every estimate inside its range (the script counts them: 0 outside). No estimate changed and no conclusion changed.
- **Caveats.** One player appeared in a shift chart but not on the game's roster (counted as a forward). Goalies aren't part of any pair.

## Open questions

- **'short' misses. Resolved 2026-11-02 (`71a1a15`): dropped.**
  - What's reported: [HockeyStats.com][hs] says that from 2023-24 the API adds missed shots with reason 'short', "much closer to fanned attempts or flubs". HockeyStats.com excludes them from Corsi, Fenwick and xG.
  - Counts here: none in 2022-23, then 940 / 1,328 / 1,280 in 2023-24 to 2025-26, playoffs included (`results/checks/shot_drift.txt` on the PC). Regular season per game: 0.66, 0.92, 0.92, and 0.97 in 2026-27 through Nov 15. None was ever a goal.
  - Effect: each carried about an average shot's xG, so the model expected goals that never came: 63.5 / 91.3 / 95.9 goals' worth in 2023-24 to 2025-26. Leaving them out raises goals ÷ xG from 1.010 to 1.017, 1.018 to 1.029 and 0.980 to 0.991 (`results/checks/shot_drift.txt`, section 1; the `71a1a15` commit message has the 2025-26 pair the wrong way round).
  - What changed: `features/build_features_fenwick.py` drops them like teammate blocks and failed bank attempts, from the table and from every previous-event lookup. Check 11 lists any left and, since 2026-11-11, stops the build if one is (0 now). v1.3 and later never saw them. Old v1.2 rows for them are still in `shot_xg`, so always join `shot_xg` through `shot_features_fenwick`.
- **Where the remaining miss sits** (`results/v1-fenwick/segments.csv`; deciles from the reliability tables in `results/v1_fenwick_train.log`; SE ≈ 1/√goals).
  - Deciles: test under-predicts the 5th–8th (O/E 1.08, 1.09, 1.10, 1.14) and sits at 0.97 in the top decile. Val's miss is in the 8th–9th (1.05, 1.07).
  - Both seasons (val / test): central shots are under-predicted (0–15°: 1.100 / 1.083; 15–30°: 1.038 / 1.086), all four 45°+ cells are over-predicted (0.93–0.95), and wrist-snap is under-predicted (1.034 / 1.069).
  - Test only: 20–40 ft at 1.077, tip-in at 0.901.
  - Reading: the trainer reads a miss in both seasons as the 2023-24 change and a test-only miss as something new in 2024-25 (`model/train_v1_fenwick.py`). The pattern is consistent with a persistent location-recording shift from 2023-24, reported by Knodell ([2024][k1], [2025][k2]). Training on 2022-23 teaches pre-change geometry.
- **Check 5.** Behind-the-line attempts per game run 0.767 / 1.245 / 0.798. The 2023-24 spike is unexplained, and 2023-24 becomes the training season after the roll-forward.
- **Check 6.** Tip-in conversion fell 8.77 → 8.34 → 7.76% and slap 5.16 → 4.94 → 4.69%, where roughly flat is expected.
- **Is 2022-23 clean?** Johnson treats 2021-22 and 2022-23 as transitional and 2023-24 onward as a separate dataset. Knodell (2025) also suggests 2022-23 may be transitional, so the training season may be partly post-change.

## Next steps

1. **Housekeeping and evidence.**
   - Delete the stray file `0`.
   - Add `tests/test_calibration_stats.py` to CI, and drop `tests/test_goalie_priors.py`, which is a copy of the builder rather than a test.
   - Commit the output behind every [not in repo] number.
   - Re-score SOG v2.3 so its O/E sits in `results/`.
   - Update the README.
2. **Population fixes before any retrain.**
   - ~~Count 'short' misses by season. If they start in 2023-24, remove them from the table and its previous-event lookups, add a check, and re-score v1-fenwick.~~ Done (`71a1a15`), see Open questions.
   - Explain the check-5 spike.
   - Check tip-in + deflected O/E before any merge.
3. **Roll forward.** Ingest 2025-26 and check SOG per team-game against Hockey-Reference's final figure. Then train 2023-24, validate 2024-25 and test 2025-26, all after the recording change. 2022-23 is used only to warm the priors.
4. **Priors cleanup:** PP μ check, PK eligibility threshold, position-specific μ and K.
5. **v1.5-fenwick:** the shooter prior on unblocked attempts, measured against v1.4's settings retrained on the same table. Tried 2026-11-04: no gain (above).
6. **v1.6-fenwick: goalie priors**, added to v1.5 and measured against it. Tried 2026-11-04: no gain (above). The EDGE comparison is still to do. Zone-only, on unblocked attempts, standardized for strength mix, with a real synthetic test. Compare them with NHL EDGE goalie numbers by location, after checking which shots EDGE counts.
7. **Location diagnostics, run alongside 3–6.**
   - EDGE team shot counts by location vs play-by-play, by season.
   - A rink-level check of recorded shot distance. Done 2026-11-10: no rink effect that reaches xG (above).
   - An outside public model's O/E by season, used only if that model wasn't trained on the seasons compared [NEED: confirm the benchmark's terms and training seasons].
8. **Simulator design.**
   - Fenwick xG plus a P(on goal | attempt) layer with trailing calibration.
   - A settle delay for post-game shot revisions, which [AP][ap] reports are now common.
   - Preseason games (type 01) excluded.

[hr]: https://www.hockey-reference.com/leagues/stats.html
[johnson]: https://hockeyanalysis.com/2025/03/21/are-changes-in-nhl-shot-data-tracking-hiding-that-teams-are-getting-better-at-defending/
[k1]: https://puckovertheglass.substack.com/p/something-strange-is-going-on-with
[k2]: https://puckovertheglass.substack.com/p/a-brief-history-of-nhl-play-by-play
[hs]: https://hockeystats.com/methodology/expected-goals
[ap]: https://www.espn.com/nhl/story/_/id/48487239/nhl-goalies-save-percentage-dips-lowest-point-three-decades