#!/usr/bin/env bash
# Refresh the site's data for the season in progress. export/morning.sh runs this every
# morning; it's fine to run by hand too. Every step is safe to rerun. By hand, look at the
# pages locally afterwards, then commit site/data/ and results/test_to_date* and push.
#
# Only one refresh runs at a time: it takes a lock (.git/refresh.lock) and stops with exit
# 75 if another one, by hand or the morning job, already has it.
#
# It works out the season from the date, and stops with exit 3 if that season has no line
# in ingest/config.py yet.
#
# Three steps can stop the refresh before anything is scored or exported (each
# exits with an error, and `set -e` stops the script there):
#   ingest.fix_shifts             a goalie the play-by-play has in net that neither
#                                 the shift chart nor the HTML report has on the ice
#   ingest.check_ingest           games complete, goals add up, no dropped shots
#   features.build_features_fenwick  shot-table checks 3, 8, 11, 12 must be 0
# If one stops it, read what it printed; nothing on the site has changed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=.venv/bin/python

# The morning job holds the lock for its whole run, push included, and says so here.
if [ "${REFRESH_LOCK_HELD:-}" != "1" ]; then
  exec 9>.git/refresh.lock
  flock -n 9 || { echo "Another refresh is running. Nothing was changed."; exit 75; }
fi

# Names each step in the output; the morning job puts the last one in its GitHub issue.
step() { echo "== step: $1"; shift; "$@"; }
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
report() { $PY -m model.report_test_to_date | tee "$TMP" && sed -n '/ to date:/,$p' "$TMP" > results/test_to_date.log; }

# The season in progress comes from the date (ingest/season.py), or give one: refresh.sh 20262027
if [ -n "${1:-}" ]; then
  SEASON="$1"
else
  echo "== step: work out the season"
  SEASON=$($PY -m ingest.season) || {
    code=$?
    if [ $code = 3 ]; then echo "== step: new season not set up"; fi
    exit $code
  }
fi
echo "Season: $SEASON"

step "load new games" $PY -m ingest.run --seasons "$SEASON"            # new official (OFF) games only
step "load shifts and rosters" $PY -m ingest.run_stage_a --season "$SEASON"
step "load missing shift charts" $PY -m ingest.run_shifts_html         # games whose shift chart came back empty
step "fix shift charts" $PY -m ingest.fix_shifts --season "$SEASON"    # lost goalies from the HTML report, clip shifts past period end
step "check the new games" $PY -m ingest.check_ingest                  # stops on missing games, goals that don't add up, dropped shots
step "build the shot table" $PY -m features.build_features_fenwick     # full rebuild, about a minute; stops if a must-be-0 check isn't
step "score the shots" $PY -m model.score_fenwick                      # xG for every attempt into shot_xg
step "export period scoring" $PY -m export.period_tables               # site/data/periods_*.json
step "export team and player pages" $PY -m export.profiles             # site/data/profiles_index.json, teams/, players/
step "export the team table" $PY -m export.team_board                  # site/data/team_board.json, every team side by side
step "export the goal map" $PY -m export.goal_map                      # site/data/goal_map.json, the rink on the home page
step "list parse warnings" $PY -m ingest.check_ingest --report-warnings  # for reading
step "report on the model" report                                      # results/test_to_date*, site/data/model_checks.json and model_report.json
step "export the linemates page" $PY -m export.linemates               # site/data/linemates.json; last, so it can't hold up the rest
git status --short site/data results
