#!/usr/bin/env bash
# The morning update: refresh the data, check it, commit and push. Netlify does the rest.
#
#   export/morning.sh             the real thing (what the schedule runs)
#   export/morning.sh --practice  everything except the commit, the push and the issue;
#                                 shows what it would have done, then puts the files back
#
# Skips the day, quietly, if a refresh is already running, the folder has uncommitted
# changes, or the branch isn't main or has commits that were never pushed. It only ever
# commits site/data and results/test_to_date*, and it never runs or changes sim/ or
# results/sim_v0/. If a step fails it pushes nothing, puts those files back the way they
# were (the database keeps the new games, so the next run catches up) and opens a GitHub
# issue that says only which step and the date, since the repo is public.
#
# Logs, on the PC only: logs/morning.log has one line a day, logs/morning-DATE.log the rest.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export PATH="$PATH:/usr/local/bin:/usr/bin:/bin" GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes -o ConnectTimeout=20}"
PY=.venv/bin/python
MINE=(site/data results/test_to_date results/test_to_date.log)
TODAY=$(date +%F)
PRACTICE=0; [ "${1:-}" = "--practice" ] && PRACTICE=1
mkdir -p logs
LOG="logs/morning-$TODAY.log"
START=""

say() { local p=""; [ $PRACTICE = 1 ] && p="practice: "; echo "$(date '+%F %H:%M') $p$*" | tee -a logs/morning.log; }
skip() { say "skipped: $*"; exit 0; }

# Back to how the files were. The folder was clean at the start, so changes here are ours.
put_back() {
  git restore --staged --worktree -- "${MINE[@]}" >>"$LOG" 2>&1
  git clean -fdq -- "${MINE[@]}" >>"$LOG" 2>&1
}

fail() {
  local name="$1"
  # The issue is public, so only plain step names get through.
  [[ "$name" =~ ^[A-Za-z0-9\ ,.-]{1,60}$ ]] || name="unknown"
  put_back
  say "FAILED at: $name. Nothing was pushed. Details in $LOG"
  local title="Morning update failed: $name" body="Step: $name
Date: $TODAY"
  if [ $PRACTICE = 1 ]; then
    printf 'It would have opened this issue:\n%s\n%s\n' "$title" "$body"
  else
    gh issue create --title "$title" --body "$body" >>"$LOG" 2>&1 || say "and the issue couldn't be opened"
  fi
  exit 1
}

exec 9>.git/refresh.lock
flock -n 9 || skip "another refresh is running"
echo "==== $(date '+%F %T')" >>"$LOG"

[ -z "$(git status --porcelain)" ] || skip "the folder has uncommitted changes"
[ "$(git rev-parse --abbrev-ref HEAD)" = "main" ] || skip "not on main"
timeout 120 git fetch -q origin main >>"$LOG" 2>&1 || fail "get the latest code"
[ "$(git rev-list --count origin/main..HEAD)" = 0 ] || skip "there are commits that were never pushed"
git merge -q --ff-only origin/main >>"$LOG" 2>&1 || fail "get the latest code"
START=$(git rev-parse HEAD)

if ! REFRESH_LOCK_HELD=1 timeout 3600 bash export/refresh.sh >>"$LOG" 2>&1; then
  fail "$(sed -n 's/^== step: //p' "$LOG" | tail -n 1)"
fi

# Every 2026-27 shot needs a v1.4.1 row, or the frozen simulator's one test is spoiled.
$PY -m model.check_scored >>"$LOG" 2>&1 || fail "check that v1.4.1 scored every shot"

# What the pages read, and the code that wrote it. The rest of the tests run in CI on the push.
for t in test_model_page test_linemates_export test_profile_metrics test_period_math; do
  $PY "tests/$t.py" >>"$LOG" 2>&1 || fail "run the tests"
done

[ -n "$(git status --porcelain -- "${MINE[@]}")" ] || { say "no new games, nothing to push"; exit 0; }
if [ "$(git rev-parse HEAD)" != "$START" ] || [ -n "$(git status --porcelain -- . ':!site/data' ':!results/test_to_date' ':!results/test_to_date.log')" ]; then
  put_back
  skip "someone started working in the folder during the update"
fi

MSG=$($PY -c 'import json; t = json.load(open("site/data/model_report.json"))["text"]; print("Morning update: data through %s, %s games in %s" % (t["last_year"], t["games"], t["season"]))' 2>>"$LOG") || fail "write the commit message"

if [ $PRACTICE = 1 ]; then
  git add -A -- "${MINE[@]}"
  echo "It would have pushed one commit to main:"
  echo "  $MSG"
  git diff --cached --shortstat
  git diff --cached --stat=100 -- . ':!site/data/players' ':!site/data/teams' | sed '$d'
  put_back
  say "passed every check. Would have pushed: $MSG"
  exit 0
fi

git add -A -- "${MINE[@]}" >>"$LOG" 2>&1 && git commit -qm "$MSG" >>"$LOG" 2>&1 || fail "commit"
if ! timeout 300 git push -q origin HEAD:main >>"$LOG" 2>&1; then
  # Take back our own commit, so tomorrow starts clean and catches up.
  [ "$(git rev-parse HEAD~1)" = "$START" ] && git reset -q --soft "$START" >>"$LOG" 2>&1
  fail "push to GitHub"
fi
say "pushed $(git rev-parse --short HEAD): $MSG"
