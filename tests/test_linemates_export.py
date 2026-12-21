"""Test export/linemates.py with made-up numbers (no database).

    python tests/test_linemates_export.py

1. The word next to this season's number: "same" when the four seasons' lift at the same
   point is inside this season's range (ends included), "lower" or "higher" when it isn't, None with an empty bin.
2. It goes by the two decimals the page shows.
3. "Same point" picks each season's first N games, and all of them once N runs out; the
   running totals behind it equal the check's own functions on those games alone.
4. The JSON has every field site/linemates.html reads, and an empty bin comes out as null.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from diagnostics import check_linemate_points as lm
from export.linemates import KEEP, SAME_POINT, FOUR, at_point, compare, payload, rows, running


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}{'' if ok else ': ' + str(detail)}")
    return ok


def fake(lift, half, empty=None):
    """What lm.analyse() returns, with these lifts; ranges are lift +/- half; one bin can be empty."""
    lift = np.array(lift + [1.2], float)                     # the last one is "all bins"
    n = np.full(len(lift), 100.0)
    if empty is not None:
        lift[empty], n[empty] = np.nan, 0
    point = {"all": {"lift": lift, "sg": np.where(np.isnan(lift), np.nan, 0.5), "n": n}}
    return {s: (point, {"all": {"lift": np.array([lift - half, lift + half])}}) for s in KEEP}


def main():
    f = 0
    print("Same, lower or higher")
    for name, lo, hi, past, want in [
        ("inside the range", 1.9, 2.2, 2.14, "same"),
        ("on the top end", 1.9, 2.14, 2.14, "same"),
        ("on the bottom end", 2.14, 2.4, 2.14, "same"),
        ("whole range under it", 2.2, 2.6, 2.75, "lower"),
        ("whole range over it", 2.8, 3.1, 2.75, "higher"),
        ("top end 2.7461 shows as 2.75, so it counts as inside", 2.2, 2.7461, 2.7509, "same"),
        ("top end 2.7449 shows as 2.74, so it doesn't", 2.2, 2.7449, 2.7509, "lower"),
        ("empty bin", None, None, 2.75, None),
    ]:
        got = compare({"lift": None if lo is None else (lo + hi) / 2, "lo": lo, "hi": hi}, {"lift": past})
        f += not check(name, got == want, got)

    print("The JSON")
    past, ours = fake([1.0, 1.3, 1.4, 1.5, 2.1], 0.02), fake([1.0, 1.3, 1.4, 1.5, 1.8], 0.1, empty=3)
    four = {"seasons": "2022-23 to 2025-26", "games": 5248, **{s: rows(past, s) for s in KEEP}}
    now = {"season": 20262027, "label": "2026-27", "games": 10, "through": "2026-10-09",
           **{s: rows(ours, s) for s in KEEP}}
    # The four seasons at every N: lift 0.1 lower than the full number until the last game.
    full = [r["lift"] for r in four["pp"]]
    saved = {s: [[[round(v - (0.1 if k < 11 else 0), 4), 0.5, k + 1] for v in full] for k in range(12)] for s in KEEP}
    f += not check("same point: after N games", at_point(saved, 10)["pp"][4] == {"bin": "55-100%", "lift": 2.0, "same": 0.5, "n": 10}, at_point(saved, 10)["pp"][4])
    f += not check("same point: a longer season gets the full number", at_point(saved, 99)["games"] == 12 and at_point(saved, 99)["pp"][4]["lift"] == 2.1)
    d = json.loads(json.dumps(payload(four, at_point(saved, now["games"]), now), allow_nan=False))
    f += not check("the word goes by the same point, not the full season",
                   compare({"lift": 2, "lo": 1.95, "hi": 2.05}, d["then"]["pp"][4]) == "same" and compare({"lift": 2, "lo": 1.95, "hi": 2.05}, d["four"]["pp"][4]) == "lower")
    f += not check("one row per link bin, in order",
                   all([r["bin"] for r in d[k][s]] == lm.BIN_LABELS for k in ("four", "now") for s in KEEP))
    f += not check("words follow the numbers", [r["vs"] for r in d["now"]["pp"]] == ["same", "same", "same", None, "lower"],
                   [r["vs"] for r in d["now"]["pp"]])
    f += not check("an empty bin is null", d["now"]["5v5"][3]["lift"] is None and d["now"]["5v5"][3]["same"] is None)

    print("Running totals")
    rng = np.random.default_rng(1)
    pairs, n = 12, 40
    P = dict(ps=np.tile(np.arange(pairs), n), nps=pairs, bin=rng.integers(0, 5, pairs * n), grp=np.zeros(pairs * n, int),
             a=rng.integers(0, 2, pairs * n).astype(float), b=rng.integers(0, 2, pairs * n).astype(float), sg=rng.integers(0, 2, pairs * n).astype(float))
    rank = np.repeat(np.arange(n), pairs)
    mixed = rng.permutation(len(rank))                       # rows don't have to come in date order
    Q = {k: v[mixed] if isinstance(v, np.ndarray) else v for k, v in P.items()}
    got = running(Q, rank[mixed], n)
    same = []
    for k in (1, 7, n):
        cut = {key: v[rank < k] if isinstance(v, np.ndarray) else v for key, v in P.items()}
        st = lm.stats(cut, np.ones(len(cut["a"])), lm.pair_rates(cut))["all"]
        same.append(np.allclose(got[k - 1], [st["both"][:5], st["sg"][:5], st["exp"][:5], st["n"][:5]]))
    f += not check("after 1, 7 and all games they equal the check's stats() on those games", all(same), same)
    real, full = json.loads(SAME_POINT.read_text()), json.loads(FOUR.read_text())
    f += not check("the saved file's last line is the saved full seasons",
                   all(at_point(real, 10 ** 6)[s] == [{k: r[k] for k in ("bin", "lift", "same", "n")} for r in full[s]] for s in KEEP))

    page = (ROOT / "site" / "linemates.html").read_text(encoding="utf-8")
    js = page.split("function drawSeason", 1)[1]
    for var, have in [("now", d["now"]), ("four", d["four"]), ("point", d["then"]), ("ours", d["now"]["pp"][4]), ("then", d["then"]["pp"][4]), ("past", d["four"]["pp"][4])]:
        reads = set(re.findall(rf"\b{var}\.(\w+)", js))
        f += not check(f"every field the page reads from {var} is there: {', '.join(sorted(reads))}",
                       reads and reads <= set(have), reads - set(have))
    ranged = set(re.findall(r"\br\.(\w+)", page.split("const range =", 1)[1].split("\n", 1)[0]))
    f += not check("and the two ends of a range", ranged == {"lo", "hi"} and ranged <= set(d["four"]["pp"][4]), ranged)
    keys = re.findall(r'\["(\w+)", "[^"]+", "[^"]+"\]', page.split("NOW_ROWS =", 1)[1].split("\n", 1)[0])
    f += not check("the page's two rows are the exporter's strengths", keys == KEEP, keys)
    words = re.findall(r"^  (\w+): \[", page.split("const VERDICT", 1)[1].split("};", 1)[0], re.M)
    f += not check("the page has a sentence for each word", sorted(words) == ["higher", "lower", "same"], words)

    print("\n" + ("All passed" if not f else f"{f} FAILED"))
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
