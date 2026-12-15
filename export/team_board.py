"""Every team side by side, for the table on the Teams & players page.

Reads the profile files export.profiles just wrote (no database) and writes
site/data/team_board.json:
  stats      the metric keys shown, in order
  seasons    newest first: {season, label, teams: {abbr: {v: [...], r: [[rank, pool, tied,
             tier] or null, ...]}}}
  on_ice     per season and group (F, D): the 5-on-5 xG share that marks the top 15%, top
             third, bottom third and bottom 15% of everyone with enough minutes, so the
             team page can color its skaters the same way ranks are colored

Run: .venv/bin/python -m export.team_board
"""
from __future__ import annotations

import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "site" / "data"
STATS = ["gf_pg", "ga_pg", "xgf_pct", "g_minus_xg", "ga_minus_xga", "xgf_pct_5v5",
         "xgf60_pp", "xga60_pk"]
SHARE = "on_xgf_pct_5v5"


def cutoffs(shares: list[float]) -> list[float] | None:
    """[top 15%, top third, bottom third, bottom 15%], counted like the ranks are."""
    n = len(shares)
    if n < 10:
        return None
    s = sorted(shares, reverse=True)
    strong, third = math.ceil(0.15 * n), round(n / 3)
    return [s[strong - 1], s[third - 1], s[n - third], s[n - strong]]


def main() -> None:
    index = json.loads((DATA / "profiles_index.json").read_text())
    need = next(m["min"] for m in index["metrics"]["skater"] if m["key"] == SHARE)
    labels = {s["season"]: s["label"] for s in index["seasons"]}
    teams: dict[int, dict] = {s: {} for s in labels}
    for path in sorted((DATA / "teams").glob("*.json")):
        for row in json.loads(path.read_text())["seasons"]:
            teams[row["season"]][path.stem] = {
                "v": [row["values"].get(k) for k in STATS],
                "r": [row["ranks"].get(k) for k in STATS]}
    shares: dict[int, dict[str, list]] = {s: {"F": [], "D": []} for s in labels}
    for path in (DATA / "players").glob("*.json"):
        p = json.loads(path.read_text())
        if p["kind"] != "skater":
            continue
        for row in p["seasons"]:
            v = row["values"].get(SHARE)
            if v is not None and row["counts"]["toi_5v5"] >= need:
                shares[row["season"]][p["group"]].append(v)
    out = {"stats": STATS,
           "seasons": [{"season": s, "label": labels[s], "teams": teams[s]}
                       for s in sorted(labels, reverse=True)],
           "on_ice": {str(s): {g: cutoffs(v) for g, v in d.items()} for s, d in shares.items()}}
    path = DATA / "team_board.json"
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"{path.name}: {len(out['seasons'])} seasons, "
          + ", ".join(f"{s['label']} {len(s['teams'])} teams" for s in out["seasons"]))


if __name__ == "__main__":
    main()
