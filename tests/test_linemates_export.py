"""Test export/linemates.py with made-up numbers (no database).

    python tests/test_linemates_export.py

1. The word next to this season's number: "same" when the four-season lift is inside this
   season's range (ends included), "lower" or "higher" when it isn't, None with an empty bin.
2. It goes by the two decimals the page shows.
3. The JSON has every field site/linemates.html reads, and an empty bin comes out as null.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from diagnostics import check_linemate_points as lm
from export.linemates import KEEP, compare, payload, rows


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
    d = json.loads(json.dumps(payload(four, now), allow_nan=False))
    f += not check("one row per link bin, in order",
                   all([r["bin"] for r in d[k][s]] == lm.BIN_LABELS for k in ("four", "now") for s in KEEP))
    f += not check("words follow the numbers", [r["vs"] for r in d["now"]["pp"]] == ["same", "same", "same", None, "lower"],
                   [r["vs"] for r in d["now"]["pp"]])
    f += not check("an empty bin is null", d["now"]["5v5"][3]["lift"] is None and d["now"]["5v5"][3]["same"] is None)

    page = (ROOT / "site" / "linemates.html").read_text(encoding="utf-8")
    js = page.split("function drawSeason", 1)[1]
    for var, have in [("now", d["now"]), ("four", d["four"]), ("ours", d["now"]["pp"][4]), ("past", d["four"]["pp"][4])]:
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
