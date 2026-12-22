"""Test export/check_fresh.py with made-up schedules (standard library only).

    python tests/test_check_fresh.py
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from export.check_fresh import message, missing, site_date

D = date.fromisoformat


def nhl(games):
    """A made-up NHL: {"2026-12-23": [(type, state), ...]}, answering a week at a time."""
    def get(day):
        get.asked.append(day)
        days = [str(day + timedelta(days=i)) for i in range(7)]
        return {"gameWeek": [{"date": d, "games": [{"gameType": t, "gameState": s} for t, s in games.get(d, [])]} for d in days]}
    get.asked = []
    return get


def main():
    f = 0

    def check(name, last, today, games, want):
        nonlocal f
        got = {str(k): v for k, v in missing(D(last), D(today), nhl(games)).items()}
        f += got != want
        print(f"  [{'OK' if got == want else 'FAIL'}] {name}{'' if got == want else f': {got}, wanted {want}'}")

    def same(name, got, want):
        nonlocal f
        f += got != want
        print(f"  [{'OK' if got == want else 'FAIL'}] {name}{'' if got == want else f': {got!r}, wanted {want!r}'}")

    done, upcoming = [(2, "OFF")], [(2, "FUT")]
    print("A normal week, games every day")
    daily = {f"2027-01-{d:02d}": done * 5 for d in range(1, 32)}
    check("this morning's run worked", "2027-01-12", "2027-01-13", daily, {})
    check("it missed this morning: a day of slack", "2027-01-11", "2027-01-13", daily, {})
    check("it missed two mornings", "2027-01-10", "2027-01-13", daily, {"2027-01-11": 5})
    check("it's been dead for ten days, more than one week of schedule", "2027-01-02", "2027-01-13", daily,
          {f"2027-01-{d:02d}": 5 for d in range(3, 12)})
    check("across New Year", "2026-12-30", "2027-01-02", {"2026-12-31": done * 9, "2027-01-01": done}, {"2026-12-31": 9})

    print("Christmas break: games on the 23rd, none on the 24th to 26th, back on the 27th")
    xmas = {"2026-12-22": done * 4, "2026-12-23": done * 13, "2026-12-27": done * 12, "2026-12-28": done * 3}
    for day in ("24", "25", "26", "27", "28"):
        check(f"site has the 23rd, checked on the {day}th", "2026-12-23", f"2026-12-{day}", xmas, {})
    check("the 27th is due on the 29th", "2026-12-23", "2026-12-29", xmas, {"2026-12-27": 12})
    check("site has the 27th, checked on the 29th", "2026-12-27", "2026-12-29", xmas, {})
    check("the 23rd never loaded: slack on the 24th", "2026-12-22", "2026-12-24", xmas, {})
    check("  flagged on the 25th, break or not", "2026-12-22", "2026-12-25", xmas, {"2026-12-23": 13})

    print("Off-season and everything that isn't a finished regular-season game")
    summer = {"2027-04-10": done * 16, "2027-06-14": [(3, "OFF")], "2027-09-22": [(1, "OFF")] * 6, "2027-10-05": done * 3, "2027-10-06": done * 8}
    check("July", "2027-06-14", "2027-07-20", summer, {})
    check("late September, preseason games only", "2027-06-14", "2027-09-30", summer, {})
    check("the day after opening night", "2027-06-14", "2027-10-06", summer, {})
    check("two days after it, still on last season", "2027-06-14", "2027-10-07", summer, {"2027-10-05": 3})
    check("two days after it, opening night loaded", "2027-10-05", "2027-10-07", summer, {})
    check("playoffs aren't checked", "2027-04-10", "2027-06-20", summer, {})
    check("the last day of the regular season is", "2027-04-09", "2027-04-12", summer, {"2027-04-10": 16})
    check("All-Star games don't count", "2027-02-04", "2027-02-10", {"2027-02-06": [(4, "OFF")] * 3}, {})
    check("a postponed game or one still listed as live doesn't", "2027-01-10", "2027-01-14", {"2027-01-11": upcoming + [(2, "LIVE")]}, {})
    check("only the finished ones count that day", "2027-01-10", "2027-01-14", {"2027-01-11": upcoming + done * 3 + [(2, "FINAL")]}, {"2027-01-11": 4})
    get = nhl(summer)
    missing(D("2027-01-12"), D("2027-01-13"), get)
    same("up to date: still asks the NHL once", get.asked, [D("2027-01-11")])

    print("The words")
    same("several days", message(D("2026-12-20"), {D("2026-12-22"): 8, D("2026-12-21"): 5}), "Site stops at Dec 20: 13 finished games missing, Dec 21 to Dec 22")
    same("one game", message(D("2026-12-20"), {D("2026-12-21"): 1}), "Site stops at Dec 20: 1 finished game missing, Dec 21")
    same("reads the date", site_date({"text": {"all_last": "January 3, 2027"}}), date(2027, 1, 3))
    real = site_date(json.loads((ROOT / "site" / "data" / "model_report.json").read_text(encoding="utf-8")))
    same("the published file has a date it can read", real >= date(2026, 12, 20), True)

    print("\n" + ("All passed" if not f else f"{f} FAILED"))
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
