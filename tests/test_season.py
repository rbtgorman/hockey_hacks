"""Test ingest/season.py with made-up dates (standard library only).

    python tests/test_season.py
"""
import importlib.util
import sys
import types
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ingest.season import may_be_empty, not_set_up, number_gaps, season_on, still_going

# The real config.py; it only needs dotenv to read passwords, so CI can do without it.
if importlib.util.find_spec("dotenv") is None:
    sys.modules["dotenv"] = types.SimpleNamespace(load_dotenv=lambda: None)
from ingest import config

SEASONS = [(20262027, "2026-09-25", "2027-07-15"), (20272028, "2027-10-01", "2028-07-15")]
GAMES = {20262027: 1344, 20272028: 1344}


def main():
    f = 0

    def check(name, ok):
        nonlocal f
        f += not ok
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")

    for day, want in {"2026-12-22": 20262027, "2027-01-01": 20262027, "2027-06-20": 20262027, "2027-09-14": 20262027,
                      "2027-09-15": 20272028, "2027-10-01": 20272028, "2027-12-31": 20272028, "2028-02-29": 20272028,
                      "2099-10-01": 20992100}.items():
        check(f"{day} is {want}", season_on(date.fromisoformat(day)) == want)
    days = [date(2026, 9, 15) + timedelta(days=i) for i in range(800)]
    check("it only ever changes on September 15",
          [d for a, d in zip(days, days[1:]) if season_on(a) != season_on(d)] == [date(2027, 9, 15), date(2028, 9, 15)])
    check("a line and a game count: set up", not_set_up(20272028, SEASONS, GAMES) == [])
    check("no line, no count, or neither: not set up", [len(not_set_up(*a)) for a in (
        (20272028, SEASONS[:1], GAMES), (20272028, SEASONS, {20262027: 1344}), (20282029, SEASONS, GAMES))] == [1, 1, 2])
    check("config.py has a game count for every season it lists", [s[0] for s in config.SEASONS] == sorted(config.SEASON_GAMES))
    n = config.SEASON_GAMES
    check("1,312 through 2025-26, 1,344 in 2026-27", [n[s] for s in (20222023, 20232024, 20242025, 20252026, 20262027)] == [1312] * 4 + [1344])
    first = lambda k: set(range(1, k + 1))
    now, before = n[20262027], n[20252026]
    check("2026-27 at 1,312 and 1,320 games: still in progress, nothing to stop for",
          all(still_going(k, now) and number_gaps(first(k), now, False) == ([], []) for k in (1312, 1320)))
    check("2026-27 at 1,344: over, nothing to stop for", not still_going(1344, now) and number_gaps(first(1344), now, True) == ([], []))
    check("2026-27 with a game 1,345: stops", number_gaps(first(1345), now, False) == ([], [1345]))
    check("2026-27 finished at 1,320: the 24 missing games stop it", number_gaps(first(1320), now, True) == (list(range(1321, 1345)), []))
    check("a hole in the season in progress is found", number_gaps(first(1320) - {700}, now, False) == ([700], []))
    check("2025-26 still ends at 1,312", not still_going(1312, before) and number_gaps(first(1313), before, True) == ([], [1313]))
    empty = lambda s, d: may_be_empty(s, date.fromisoformat(d), SEASONS)
    check("no games is fine before opening night and for two weeks after the start date", empty(20272028, "2027-09-15") and empty(20272028, "2027-10-15"))
    check("after that it's an error again", not empty(20272028, "2027-10-16") and not empty(20262027, "2026-12-22"))
    check("and always an error for a season with no line", not empty(20282029, "2028-09-20"))

    print("\n" + ("All passed" if not f else f"{f} FAILED"))
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
