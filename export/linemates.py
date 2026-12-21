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
needs no change here. Regular season only. Read-only on the database.

"then" is the four seasons at the same point: each one's first N regular-season games by
date, N = this season's count, pooled, with each pair's rates worked out from those games
only. That matters because few games together pulls lift toward 1 (point 8 in the check), so
part of any gap to the full seasons is built in. Every N is worked out once (--same-point)
and saved in results/checks/linemates_same_point.json. Each of this season's bins gets "vs",
how it compares with "then" (see compare()).

Run (repo root):
    .venv/bin/python -m export.linemates                        # this season, writes the JSON
    .venv/bin/python -m export.linemates --through 2026-11-16   # only games up to a date; prints, writes nothing
    .venv/bin/python -m export.linemates --four-seasons         # once: the four finished seasons
    .venv/bin/python -m export.linemates --same-point           # once, after that: the same, at every N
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
SAME_POINT = ROOT / "results" / "checks" / "linemates_same_point.json"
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


def compare(now, then):
    """This season's bin against the four seasons' at the same point: "same" when their lift is inside
    this season's range, "lower" or "higher" when this season's whole range is under or over
    it, None with nothing to compare. Uses the two decimals the page shows, so anyone can
    check the word against the numbers next to it."""
    if None in (now["lift"], now["lo"], now["hi"], then["lift"]):
        return None
    lo, hi, past = round(now["lo"], 2), round(now["hi"], 2), round(then["lift"], 2)
    return "lower" if hi < past else "higher" if lo > past else "same"


def payload(four, then, now):
    """What the page reads: all three, with "vs" on each of this season's bins."""
    return {"four": four, "then": then, "now": {**now, **{
        s: [{**n, "vs": compare(n, t)} for n, t in zip(now[s], then[s])] for s in KEEP}}}


def at_point(saved, games):
    """The four seasons after `games` games each (after all of them, if this season is longer)."""
    k = min(games, len(saved["5v5"]))
    return {"games": k, **{s: [dict(zip(("bin", "lift", "same", "n"), (lab, *cell)))
                               for lab, cell in zip(lm.BIN_LABELS, saved[s][k - 1])] for s in KEEP}}


def running(P, rank, n_games):
    """Per link bin after each of a season's first 1, 2, ... n_games games: sums of both, same goal,
    expected and pair-games, [n_games, 4, bins]. The same sums as the check's stats() on those
    games alone, kept as running totals per pair instead of starting over for every N."""
    nb = len(lm.BIN_LABELS)
    order = np.argsort(rank, kind="stable")
    ends = np.searchsorted(rank[order], np.arange(n_games), side="right")
    games, pa, pb = np.zeros(P["nps"]), np.zeros(P["nps"]), np.zeros(P["nps"])
    cell, sums, out = np.zeros((P["nps"], nb)), np.zeros((4, nb)), np.zeros((n_games, 4, nb))
    start = 0
    for k, end in enumerate(ends):
        i = order[start:end]                              # a pair plays a game once, so no repeats in i
        ps, b, both = P["ps"][i], P["bin"][i], P["a"][i] * P["b"][i]
        games[ps] += 1
        pa[ps] += P["a"][i]
        pb[ps] += P["b"][i]
        cell[ps, b] += 1
        sums[0] += np.bincount(b, both, nb)
        sums[1] += np.bincount(b, both * P["sg"][i], nb)
        sums[3] += np.bincount(b, None, nb)
        sums[2] = (pa * pb / np.maximum(games, 1) ** 2) @ cell
        out[k] = sums
        start = end
    return out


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


def same_point():
    """The four seasons at every N, pooled. Stops unless the last one is the saved full seasons."""
    total = {s: 0 for s in KEEP}
    for season in lm.MAIN_SEASONS:
        data, _goals, _games = build([season])
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute("""SELECT game_id FROM games WHERE season = %s AND game_type = 2
                           AND game_state = 'OFF' ORDER BY game_date, game_id""", (season,))
            rank_of = {g: k for k, (g,) in enumerate(cur.fetchall())}
        rank = np.array([rank_of[g] for g in data["game"]])
        for s in KEEP:
            total[s] = total[s] + running(lm.prep(data, s), rank[data[f"eit_{s}"] > 0], len(rank_of))
    out = {"seasons": f"{label(lm.MAIN_SEASONS[0])} to {label(lm.MAIN_SEASONS[-1])}",
           "about": "Line N of each list: after each season's first N games, [lift, same-goal share, pair-games] per link bin."}
    with np.errstate(invalid="ignore", divide="ignore"):
        for s, t in total.items():
            lift, same = t[:, 0] / t[:, 2], t[:, 1] / t[:, 0]
            out[s] = [[[num(lift[k, b]), num(same[k, b]), int(t[k, 3, b])] for b in range(len(lm.BIN_LABELS))]
                      for k in range(len(t))]
    four, last = json.loads(FOUR.read_text()), at_point(out, 10 ** 6)
    for s in KEEP:
        full = [{k: r[k] for k in ("bin", "lift", "same", "n")} for r in four[s]]
        if last[s] != full:
            sys.exit(f"STOPPING: at {last['games']} games, {s} isn't the saved full seasons:\n{last[s]}\n{full}")
    print(f"At {last['games']:,} games it equals {FOUR.name} exactly.")
    lines = ",\n".join(f' "{s}": [\n' + ",\n".join(json.dumps(r, separators=(",", ":")) for r in out[s]) + "\n ]" for s in KEEP)
    SAME_POINT.write_text(f'{{\n "seasons": {json.dumps(out["seasons"])},\n "about": {json.dumps(out["about"])},\n{lines}\n}}\n')
    print(f"{SAME_POINT.name}: every N from 1 to {last['games']:,}")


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
    ap.add_argument("--same-point", action="store_true", help="work out and save those seasons at every N (once)")
    ap.add_argument("--through", metavar="YYYY-MM-DD", help="only games up to this date; prints, writes nothing")
    a = ap.parse_args()
    if a.four_seasons:
        show(four_seasons(), "Four seasons")
        return
    if a.same_point:
        same_point()
        return
    for path, flag in ((FOUR, "--four-seasons"), (SAME_POINT, "--same-point")):
        if not a.through and not path.exists():
            sys.exit(f"STOPPING: {path.name} is missing. Run {flag} once.")
    now = this_season(a.through)
    show(now, f"{now['label']} through {now['through']}")
    if a.through:
        return
    then = at_point(json.loads(SAME_POINT.read_text()), now["games"])
    OUT.write_text(json.dumps(payload(json.loads(FOUR.read_text()), then, now),
                              separators=(",", ":")) + "\n")
    print(f"\n{OUT.name}: {now['games']:,} games in {now['label']}, through {now['through']}")


if __name__ == "__main__":
    main()
