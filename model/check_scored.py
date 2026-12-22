"""Stop if any shot of the season in progress has no v1.4.1-fenwick row in shot_xg.

The frozen simulator reads only v1.4.1's rows, with an inner join, so a shot without one
would drop out of its one 800-game test with no error. That's why the version is written out
here and doesn't follow the live model. Read-only.

    .venv/bin/python -m model.check_scored
"""
import sys

from ingest.db import pg_conn

VERSION, SEASON = "v1.4.1-fenwick", 20262027


def main() -> None:
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT count(*), count(x.shot_id)
            FROM shot_features_fenwick f
            JOIN shots s ON s.shot_id = f.shot_id
            JOIN games g ON g.game_id = s.game_id
            LEFT JOIN shot_xg x ON x.shot_id = f.shot_id AND x.model_version = %s
            WHERE g.season = %s""", (VERSION, SEASON))
        shots, scored = cur.fetchone()
    print(f"{SEASON}: {shots:,} shots, {scored:,} with a {VERSION} row")
    if not shots or scored != shots:
        sys.exit(f"STOPPING: {shots - scored:,} shots have no {VERSION} row." if shots else "STOPPING: no shots found.")


if __name__ == "__main__":
    main()
