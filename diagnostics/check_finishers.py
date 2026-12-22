"""Who keeps scoring above their xG? The numbers behind site/finishers.html.

Reads only site/data/players/*.json (goals and xG per skater per regular season, from
export/profiles.py), so it needs no database. xG doesn't know who's shooting, so goals / xG
is the finishing. Each season's xG is first scaled so the whole league comes out at 1.

THE ESTIMATE
A player's goals are Poisson with mean xG x skill, and skill varies between players around 1
(a gamma with strength k, in expected goals). k is fit by maximum likelihood on the seasons
before the one being predicted. The estimate is (goals + k) / (xG + k): a short record sits
near 1 and a long one speaks for itself. The range is the middle 95% of the gamma.

THE TEST
Fit on 2022-23 to 2024-25, checked on 2025-26, which the estimate never saw.

THE VERDICT (fixed rule, this season's ten biggest goals minus xG)
"bet on it" if the whole range is above 1, otherwise "not proven yet".

Run (repo root): python3 -m diagnostics.check_finishers
The page is a dated memo on the data through 2026-12-20. Later refreshes change the input
files, so a rerun will differ; results/checks/finishers.txt is the record.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

PLAYERS = Path(__file__).resolve().parent.parent / "site" / "data" / "players"
SEASONS = [20222023, 20232024, 20242025, 20252026]
NOW = 20262027
MIN_XG = 20      # xG before the tested season, to be in the five groups
HOT = 8          # goals above xG that makes a "hot season"
MIN_GP = 20      # games this season, to be on the lists


def load() -> list[dict]:
    out = []
    for path in sorted(PLAYERS.glob("*.json")):
        d = json.loads(path.read_text())
        if d["kind"] == "skater":
            out.append({"name": d["name"], "group": d["group"], "s": {
                s["season"]: {"g": s["counts"]["goals"], "x": s["counts"]["ixg"],
                              "gp": s["counts"]["gp"], "team": s["teams"][0][0]}
                for s in d["seasons"]}})
    for season in SEASONS + [NOW]:   # scale each season's xG to the league's goals
        rows = [p["s"][season] for p in out if season in p["s"]]
        scale = sum(r["g"] for r in rows) / sum(r["x"] for r in rows)
        for r in rows:
            r["x"] *= scale
    return out


def total(p: dict, seasons) -> tuple[int, float]:
    rows = [p["s"][s] for s in seasons if s in p["s"]]
    return sum(r["g"] for r in rows), sum(r["x"] for r in rows)


def fit_k(data: list[tuple[int, float]]) -> float:
    def loglik(k):
        return sum(math.lgamma(g + k) - math.lgamma(k) + k * math.log(k / (k + x))
                   + g * math.log(x / (k + x)) for g, x in data if x > 0)
    return max(range(5, 1001), key=loglik)


def gamma_q(shape: float, rate: float, z: float) -> float:
    """Gamma quantile, Wilson-Hilferty (shapes here are 90+, so it's close to exact)."""
    c = 1 / (9 * shape)
    return shape / rate * (1 - c + z * math.sqrt(c)) ** 3


def estimate(g: int, x: float, k: float) -> tuple[float, float, float]:
    return (g + k) / (x + k), gamma_q(g + k, x + k, -1.96), gamma_q(g + k, x + k, 1.96)


def main() -> None:
    players = load()
    print(f"{len(players):,} skaters, regular season, 2022-23 to 2026-27 so far\n")

    before, after = SEASONS[:3], SEASONS[3]
    k = fit_k([total(p, before) for p in players])
    rows = []
    for p in players:
        g, x = total(p, before)
        if x >= MIN_XG and after in p["s"]:
            rows.append((estimate(g, x, k)[0], g, x, p["s"][after]["g"], p["s"][after]["x"]))
    rows.sort()
    n = len(rows)
    print(f"1. THE TEST: grouped on 2022-25, checked on 2025-26 (k = {k}, {n} skaters with "
          f"{MIN_XG}+ xG before)\n   goals per 10 xG; range = 95% from luck in the goals")
    print("   group     before  estimate  2025-26  range         goals   xG")
    for i in range(5):
        q = rows[i * n // 5:(i + 1) * n // 5]
        h, y = sum(r[3] for r in q), sum(r[4] for r in q)
        w = 1.96 * math.sqrt(h) / y
        print(f"   {i + 1} of 5  {10 * sum(r[1] for r in q) / sum(r[2] for r in q):7.2f}"
              f"{10 * sum(r[0] * r[4] for r in q) / y:10.2f}{10 * h / y:9.2f}"
              f"  {10 * (h / y - w):5.2f}-{10 * (h / y + w):5.2f}{h:8,}{y:7.0f}")

    print(f"\n2. ONE HOT SEASON: skaters {HOT}+ goals above xG, and the season after")
    tot = [0, 0.0, 0, 0.0, 0]
    for a, b in zip(SEASONS, SEASONS[1:]):
        hot = [p["s"] for p in players if a in p["s"] and b in p["s"]
               and p["s"][a]["g"] - p["s"][a]["x"] >= HOT]
        v = [sum(s[a]["g"] for s in hot), sum(s[a]["x"] for s in hot),
             sum(s[b]["g"] for s in hot), sum(s[b]["x"] for s in hot), len(hot)]
        tot = [t + u for t, u in zip(tot, v)]
        print(f"   {a}: {v[4]:3} skaters, {10 * v[0] / v[1]:.2f} per 10 xG, then {10 * v[2] / v[3]:.2f}")
    r1, r2 = tot[0] / tot[1], tot[2] / tot[3]
    print(f"   all three: {tot[4]} skaters, {10 * r1:.2f} then {10 * r2:.2f} "
          f"({(r2 - 1) / (r1 - 1):.0%} of the edge stayed)")

    k = fit_k([total(p, SEASONS) for p in players])
    now = []
    for p in players:
        s = p["s"].get(NOW)
        if s and s["gp"] >= MIN_GP:
            g, x = total(p, SEASONS)
            now.append((s["g"] - s["x"], p, s, g, x, estimate(g + s["g"], x + s["x"], k),
                        estimate(g, x, k)))
    now.sort(key=lambda r: -r[0])
    head = ("   player            team  this season   four seasons before  "
            "per 10 xG (range)      verdict")

    def line(r, verdict):
        _, p, s, g, x, (m, lo, hi), _ = r
        return (f"   {p['name']:17} {s['team']}  {s['g']:3} on {s['x']:5.1f}   {g:4} on {x:6.1f}"
                f"          {10 * m:5.2f} ({10 * lo:5.2f}-{10 * hi:5.2f})   {verdict}")

    print(f"\n3. THIS SEASON'S TEN BIGGEST GOALS MINUS xG (k = {k}; per 10 xG uses every season)")
    print(head)
    for r in now[:10]:
        print(line(r, "bet on it" if r[5][1] > 1 else "not proven yet"))

    print("\n4. PROVEN BEFORE THIS SEASON (range on the four seasons all above 1) AND 4+ GOALS "
          "UNDER xG NOW")
    print(head)
    for r in reversed(now):
        if r[6][1] > 1 and r[0] <= -4:
            print(line(r, "still above 1" if r[5][1] > 1 else "range now includes 1"))


if __name__ == "__main__":
    main()
