"""Which season is in progress, worked out from the date.

export/refresh.sh asks this which season to load. A new season counts from September 15,
before any opening night so far, and lasts until the next one. If it has no line in
ingest/config.py's SEASONS or no number in its SEASON_GAMES yet, this exits with NOT_SET_UP
and the refresh stops, so the morning job opens an issue ("new season not set up") instead
of quietly loading nothing.

Also here, because they need nothing but the standard library: the rules that compare the
games we have with how many the season has (ingest/check_ingest.py, export/profiles.py,
diagnostics/check_data_audit.py).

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


def not_set_up(season: int, seasons, season_games) -> list[str]:
    """What ingest/config.py is missing for this season. Empty means it's set up."""
    out = []
    if not any(s[0] == season for s in seasons):
        out.append("no line in SEASONS (season, first day, last day with playoffs)")
    if season not in season_games:
        out.append("no number in SEASON_GAMES (regular-season games, every team's added up)")
    return out


def still_going(games: int, full: int) -> bool:
    """Is the regular season still being played, with this many of its games in?"""
    return games < full


def number_gaps(have: set[int], full: int, finished: bool) -> tuple[list[int], list[int]]:
    """(missing, extra) regular-season game numbers. A finished season should have 1 to full,
    one in progress 1 to its highest. Extra is anything above full."""
    top = full if finished else min(max(have, default=0), full)
    return sorted(set(range(1, top + 1)) - have), sorted(n for n in have if n > full)


def may_be_empty(season: int, day: date, seasons) -> bool:
    """No games is normal up to GRACE_DAYS after the season's start date, and a problem later."""
    return any(s[0] == season and day <= date.fromisoformat(s[1]) + timedelta(days=GRACE_DAYS)
               for s in seasons)


def main() -> int:
    from .config import SEASON_GAMES, SEASONS

    season = season_on(date.today())
    lacks = not_set_up(season, SEASONS, SEASON_GAMES)
    if lacks:
        print(f"STOPPING: {season} isn't set up in ingest/config.py: {'; '.join(lacks)}.", file=sys.stderr)
        return NOT_SET_UP
    print(season)
    return 0


if __name__ == "__main__":
    sys.exit(main())
