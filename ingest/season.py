"""Which season is in progress, worked out from the date.

export/refresh.sh asks this which season to load. A new season counts from September 15,
before any opening night so far, and lasts until the next one. If it has no line in
ingest/config.py's SEASONS yet, this exits with NOT_SET_UP and the refresh stops, so the
morning job opens an issue ("new season not set up") instead of quietly loading nothing.

    .venv/bin/python -m ingest.season        # prints 20262027
"""
from __future__ import annotations

import sys
from datetime import date, timedelta

NEW_SEASON = (9, 15)     # month, day
NOT_SET_UP = 3           # exit code; refresh.sh looks for it
GRACE_DAYS = 14          # how long after its start date a season may still have no games


def season_on(day: date) -> int:
    """2027-10-01 -> 20272028, 2027-06-01 -> 20262027."""
    y = day.year if (day.month, day.day) >= NEW_SEASON else day.year - 1
    return y * 10000 + y + 1


def is_set_up(season: int, seasons) -> bool:
    return any(s[0] == season for s in seasons)


def may_be_empty(season: int, day: date, seasons) -> bool:
    """No games is normal up to GRACE_DAYS after the season's start date, and a problem later."""
    return any(s[0] == season and day <= date.fromisoformat(s[1]) + timedelta(days=GRACE_DAYS)
               for s in seasons)


def main() -> int:
    from .config import SEASONS

    season = season_on(date.today())
    if not is_set_up(season, SEASONS):
        print(f"STOPPING: {season} has no line in SEASONS in ingest/config.py. Add one "
              "(season, first day, last day with playoffs).", file=sys.stderr)
        return NOT_SET_UP
    print(season)
    return 0


if __name__ == "__main__":
    sys.exit(main())
