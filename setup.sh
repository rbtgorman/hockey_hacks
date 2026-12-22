#!/usr/bin/env bash
# First-time setup, start to finish: database, games, shot tables, models, site data.
# The same steps as "Running it" in README.md, in the same order. Run from the repo root,
# after copying .env.example to .env and filling in your database login:
#     ./setup.sh
# It stops at the first step that fails. Safe to run again: games already downloaded are
# skipped. For an in-season update use export/refresh.sh instead.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  echo "No .env file. Copy .env.example to .env and fill in your database login first." >&2
  exit 1
fi
if [ -f model/artifacts/xg_v1_4_1_fenwick.pkl ]; then
  echo "The live model is already here, so setup is done. Running this again would retrain" >&2
  echo "every model and rewrite results/. For new games, run export/refresh.sh." >&2
  exit 1
fi

PY=.venv/bin/python
[ -x "$PY" ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt

# Read the login the way ingest/config.py does, so passwords with odd characters work.
# One value per line; the password goes to psql through the environment, never printed.
{ read -r PGHOST; read -r PGPORT; read -r PGDATABASE; read -r PGUSER; read -r PGPASSWORD; } < <(
  "$PY" -c 'import os, ingest.config
for k, d in (("HOST", "localhost"), ("PORT", "5432"), ("DB", "hockeyviz"), ("USER", "postgres"), ("PASSWORD", "")):
    print(os.getenv("PG_" + k, d))')
export PGHOST PGPORT PGDATABASE PGUSER PGPASSWORD

echo "== 1. Database"
psql -d "$PGDATABASE" -qc 'SELECT 1' >/dev/null 2>&1 || createdb "$PGDATABASE"
psql -q -v ON_ERROR_STOP=1 -f db/schema.sql -f db/schema_stage_a.sql \
     -f db/migrations/002_plays_context_actors.sql

echo "== 2. Games (thousands of them, so this takes a while)"
"$PY" -m ingest.run --seasons all
"$PY" -m ingest.run_stage_a --seasons all
"$PY" -m ingest.run_shifts_html
"$PY" -m ingest.fix_shifts
"$PY" -m ingest.check_ingest

echo "== 3. Shot tables"
"$PY" -m features.build_features
"$PY" -m features.build_features_fenwick

echo "== 4. Models, each one compared with the one before"
"$PY" -m model.train_v1_fenwick
"$PY" -m model.train_v1_1_fenwick
"$PY" -m model.train_v1_2_fenwick
"$PY" -m model.train_v1_3_fenwick
"$PY" -m model.train_v1_4_fenwick --stage final
"$PY" -m model.train_v1_4_1_fenwick

echo "== 5. Scores and site data"
"$PY" -m model.score_fenwick
"$PY" -m export.period_tables
"$PY" -m export.profiles
"$PY" -m export.team_board
"$PY" -m export.goal_map
"$PY" -m export.linemates
echo "Done. See it with: python3 -m http.server 8765 --directory site"
