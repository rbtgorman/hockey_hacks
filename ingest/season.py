"""How many regular-season games we have, against how many the season has (SEASON_GAMES in
ingest/config.py). Used by ingest/check_ingest.py, export/profiles.py and
diagnostics/check_data_audit.py. Standard library only, so CI can test it.
"""
from __future__ import annotations


def still_going(games: int, full: int) -> bool:
    """Is the regular season still being played, with this many of its games in?"""
    return games < full


def number_gaps(have: set[int], full: int, finished: bool) -> tuple[list[int], list[int]]:
    """(missing, extra) regular-season game numbers. A finished season should have 1 to full,
    one in progress 1 to its highest. Extra is anything above full."""
    top = full if finished else min(max(have, default=0), full)
    return sorted(set(range(1, top + 1)) - have), sorted(n for n in have if n > full)
