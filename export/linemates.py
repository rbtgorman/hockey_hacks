"""Do linemates score together, this season next to the last four: site/data/linemates.json.

The method, and all the counting, is diagnostics/check_linemate_points.py (its functions
are used as they are). For even strength (5-on-5) and the power play, each link bin gets:
    lift    times as often as chance that both teammates get a point
    lo, hi  its 95% range, from 1,000 game resamples
    same    share of those games where both were in on the same goal
    n       pair-games
"four" is 2022-23 to 2025-26. Those seasons are over, so they're worked out once
(--four-seasons) and saved in results/checks/linemates_four_seasons.json; a normal run only
reads that file. "now" is the newest season with a finished regular-season game, and its seed
is the season's own number, so the same games always give the same ranges and a new season
needs no change here. Each of its bins also gets "vs", how it compares with the four seasons
(see compare()). Regular season only. Read-only on the database.

Run (repo root):
    .venv/bin/python -m export.linemates                        # this season, writes the JSON
    .venv/bin/python -m export.linemates --through 2026-11-16   # only games up to a date; prints, writes nothing
    .venv/bin/python -m export.linemates --four-seasons         # once: the four finished seasons
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from diagnostics import check_linemate_points as lm
from ingest.db import pg_conn

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "data" / "linemates.json"
FOUR = ROOT / "results" / "checks" / "linemates_four_seasons.json"
KEEP = ["5v5", "pp"]


def num(v, d=4):
    """A rounded float, or None when there was nothing to divide by (an empty bin)."""
    v = float(v)
    return round(v, d) if math.isfinite(v) else None


def rows(res, s):
    """One strength's link bins, every pair (not split by position)."""
    point, rng = res[s][0]["all"], res[s][1]["all"]
    return [{"bin": lab, "lift": num(point["lift"][k]), "lo": num(rng["lift"][0][k]),
             "hi": num(rng["lift"][1][k]), "same": num(point["sg"][k]), "n": int(point["n"][k])}
            for k, lab in enumerate(lm.BIN_LABELS)]


def compare(now, four):
    """This season's bin against the four seasons': "same" when the four-season lift is inside
    this season's range, "lower" or "higher" when this season's whole range is under or over
    it, None with nothing to compare. Uses the two decimals the page shows, so anyone can
    check the word against the numbers next to it."""
    if None in (now["lift"], now["lo"], now["hi"], four["lift"]):
        return None
    lo, hi, past = round(now["lo"], 2), round(now["hi"], 2), round(four["lift"], 2)
    return "lower" if hi < past else "higher" if lo > past else "same"


def payload(four, now):
    """What the page reads: both sides, with "vs" on each of this season's bins."""
    return {"four": four, "now": {**now, **{s: [{**n, "vs": compare(n, f)} for n, f in zip(now[s], four[s])]
                                            for s in KEEP}}}


def build(seasons):
    """The check's pair-games, stopping on its own must-be-zero check."""
    data, goals, _names, games, issues = lm.build(seasons)
    if issues.get("together > a player's TOI"):
        sys.exit(f"STOPPING: a pair has more time together than one of them played: {issues}")
    print(f"Issues while building: {issues or 'none'}")
    return data, goals, games


def label(season):
    return f"{str(season)[:4]}-{str(season)[6:]}"


def four_seasons():
    data, goals, games = build(lm.MAIN_SEASONS)
    if not lm.check_points(goals, games):
        sys.exit("STOPPING: season points don't match the official totals.")
    # All three strengths, in the check's order: it's the first thing that draws from the
    # seed there too, so the ranges come out the same as in linemate_points.txt.
    res = lm.analyse(data, "four seasons", np.random.default_rng(lm.SEED))
    out = {"seasons": f"{label(lm.MAIN_SEASONS[0])} to {label(lm.MAIN_SEASONS[-1])}",
           "games": len(np.unique(data["game"])), **{s: rows(res, s) for s in KEEP}}
    FOUR.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{FOUR.name}: {out['games']:,} games")
    return out


def this_season(through=None):
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT MAX(season) FROM games WHERE game_type = 2 AND game_state = 'OFF'")
        season = cur.fetchone()[0]
        cur.execute("""SELECT game_id, game_date FROM games
                       WHERE game_type = 2 AND game_state = 'OFF' AND season = %s""", (season,))
        dates = {g: str(d) for g, d in cur.fetchall()}
    if season in lm.MAIN_SEASONS:
        sys.exit(f"STOPPING: the newest season is {label(season)}, one of the four finished ones.")
    data, _goals, _games = build([season])
    if through:
        keep = np.array([dates[g] <= through for g in data["game"]])
        data = {c: v[keep] for c, v in data.items()}
    used = np.unique(data["game"]).tolist()
    res = lm.analyse(data, label(season), np.random.default_rng(season), strengths=KEEP)
    return {"season": season, "label": label(season), "games": len(used),
            "through": max(dates[g] for g in used), **{s: rows(res, s) for s in KEEP}}


def show(d, title):
    print(f"\n{title}: {d['games']:,} games")
    for s in KEEP:
        print(f"  {lm.STRENGTH_NAME[s]}")
        for r in d[s]:
            if r["lift"] is None:
                print(f"    {r['bin']:8s} {r['n']:>9,d}  nothing to compare")
                continue
            same = "-" if r["same"] is None else f"{r['same'] * 100:.0f}%"
            print(f"    {r['bin']:8s} {r['n']:>9,d}  {r['lift']:.2f} ({r['lo']:.2f}-{r['hi']:.2f})  same goal {same}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--four-seasons", action="store_true", help="work out and save the finished seasons (once)")
    ap.add_argument("--through", metavar="YYYY-MM-DD", help="only games up to this date; prints, writes nothing")
    a = ap.parse_args()
    if a.four_seasons:
        show(four_seasons(), "Four seasons")
        return
    if not a.through and not FOUR.exists():
        sys.exit(f"STOPPING: {FOUR} is missing. Run --four-seasons once.")
    now = this_season(a.through)
    show(now, f"{now['label']} through {now['through']}")
    if a.through:
        return
    OUT.write_text(json.dumps(payload(json.loads(FOUR.read_text()), now),
                              separators=(",", ":")) + "\n")
    print(f"\n{OUT.name}: {now['games']:,} games in {now['label']}, through {now['through']}")


if __name__ == "__main__":
    main()
