"""Is the site missing regular-season games the NHL finished two or more days ago?

.github/workflows/site-data-check.yml runs this once a day on GitHub, so it also catches the
PC being off or the morning job (export/morning.sh) never starting. The two days leave a day
of slack: one missed morning is fine, a second one in a row with games to load isn't.

The site's date is "all_last" in site/data/model_report.json, the newest game in all the
data. ("last_year" is the model tab's season only, so it stops when that season does.)
The schedule comes from the NHL's public API. Standard library only.

    python -m export.check_fresh        # exit 0 up to date, 1 behind or couldn't check
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

REPORT = Path(__file__).resolve().parent.parent / "site" / "data" / "model_report.json"
URL = "https://api-web.nhle.com/v1/schedule/{}"      # that date and the six after it
SLACK_DAYS = 2
REGULAR = 2
FINISHED = {"OFF", "FINAL"}      # postponed, upcoming and live games are anything else


def site_date(report: dict) -> date:
    return datetime.strptime(report["text"]["all_last"], "%B %d, %Y").date()


def fetch(day: date) -> dict:
    req = urllib.request.Request(URL.format(day), headers={"User-Agent": "hockey-hacks-site-check"})
    for wait in (5, 20, None):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r)
        except (OSError, ValueError):
            if wait is None:
                raise
            time.sleep(wait)


def missing(last: date, today: date, get=fetch) -> dict[date, int]:
    """{day: finished regular-season games} after the site's date, up to two days ago.

    Asks the NHL at least once even when the site is up to date, so if the API ever stops
    answering, that shows up right away and not on the day it's needed."""
    end, out = today - timedelta(days=SLACK_DAYS), {}
    day = min(last + timedelta(days=1), end)
    while day <= end:
        for d in get(day)["gameWeek"]:
            when = date.fromisoformat(d["date"])
            n = sum(g["gameType"] == REGULAR and g["gameState"] in FINISHED for g in d["games"])
            if n and last < when <= end:
                out[when] = n
        day += timedelta(days=7)
    return out


def short(d: date) -> str:
    return f"{d:%b} {d.day}"


def message(last: date, gone: dict[date, int]) -> str:
    if not gone:
        return f"Up to date: site has games through {short(last)}"
    n, a, b = sum(gone.values()), min(gone), max(gone)
    return (f"Site stops at {short(last)}: {n} finished game{'s' if n > 1 else ''} missing, "
            f"{short(a)}{'' if a == b else ' to ' + short(b)}")


def main() -> int:
    try:
        last = site_date(json.loads(REPORT.read_text(encoding="utf-8")))
        gone = missing(last, datetime.now(ZoneInfo("America/New_York")).date())
        status, words = ("behind" if gone else "ok"), message(last, gone)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"{type(e).__name__}: {e}")
        status, words = "error", "Couldn't check: the NHL schedule or the site's date didn't load"
    print(words)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"status={status}\nwords={words}\n")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
