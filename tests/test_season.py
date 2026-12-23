"""Test ingest/season.py and the games per season in ingest/config.py (standard library only).

    python tests/test_season.py
"""
import importlib.util
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ingest.season import number_gaps, still_going

# The real config.py; it only needs dotenv to read passwords, so CI can do without it.
if importlib.util.find_spec("dotenv") is None:
    sys.modules["dotenv"] = types.SimpleNamespace(load_dotenv=lambda: None)
from ingest import config


def main():
    f = 0

    def check(name, ok):
        nonlocal f
        f += not ok
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")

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
    print("\n" + ("All passed" if not f else f"{f} FAILED"))
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
