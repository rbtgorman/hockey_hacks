"""Where every goal this season was shot from, for the rink on the home page.

Writes site/data/goal_map.json: {season, label, through, goals: [[x, y], ...]}, in the
NHL's feet with the attacking net at x = 89. Goals come from shot_features_fenwick, the
table the model reads, so shootout goals are out and the count matches the model tab's
once model.report_test_to_date has been rerun on the same data. Read-only on the database.

Run: .venv/bin/python -m export.goal_map
"""
from __future__ import annotations

import json
from pathlib import Path

from ingest.db import pg_conn

OUT = Path(__file__).resolve().parent.parent / "site" / "data" / "goal_map.json"
SQL = """
    SELECT s.x_norm, s.y_norm
    FROM shot_features_fenwick f
    JOIN shots s USING (shot_id)
    JOIN games g ON g.game_id = s.game_id
    WHERE g.season = %s AND f.is_goal AND s.x_norm IS NOT NULL AND s.y_norm IS NOT NULL
    ORDER BY g.game_date, s.game_id, s.game_seconds, s.shot_id
"""


def main() -> None:
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT MAX(season) FROM games")
        season = cur.fetchone()[0]
        cur.execute("SELECT MAX(game_date) FROM games WHERE season = %s", (season,))
        through = cur.fetchone()[0]
        cur.execute(SQL, (season,))
        goals = [[round(x), round(y)] for x, y in cur.fetchall()]
    label = f"{str(season)[:4]}-{str(season)[6:]}"
    OUT.write_text(json.dumps({"season": season, "label": label, "through": str(through),
                               "goals": goals}, separators=(",", ":")) + "\n")
    print(f"{OUT.name}: {len(goals):,} goals in {label}, through {through}")


if __name__ == "__main__":
    main()
