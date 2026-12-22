"""Test ingest/season.py with made-up dates (standard library only).

    python tests/test_season.py
"""
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ingest.season import is_set_up, may_be_empty, season_on

SEASONS = [(20262027, "2026-09-25", "2027-07-15"), (20272028, "2027-10-01", "2028-07-15")]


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
    check("a season with a line is set up, one without isn't", is_set_up(20272028, SEASONS) and not is_set_up(20282029, SEASONS))
    empty = lambda s, d: may_be_empty(s, date.fromisoformat(d), SEASONS)
    check("no games is fine before opening night and for two weeks after the start date", empty(20272028, "2027-09-15") and empty(20272028, "2027-10-15"))
    check("after that it's an error again", not empty(20272028, "2027-10-16") and not empty(20262027, "2026-12-22"))
    check("and always an error for a season with no line", not empty(20282029, "2028-09-20"))

    print("\n" + ("All passed" if not f else f"{f} FAILED"))
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
