"""Test export/model_page.py with made-up numbers (standard library only).

    python tests/test_model_page.py

1. Each wording rule, on both sides and at its edge.
2. The JSON has a name for every slot in site/index.html and site/methods.html.
3. The index files' "built at" time stays put when nothing else in the file changed.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from export import model_page as mp
from export.built_at import keep_if_same


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}{'' if ok else ': ' + str(detail)}")
    return not ok


def made_up(gap=(-0.0004, -0.0007, 0.0001)):
    m = lambda ll, tip: {"n": 1000, "xg": 80.2, "log_loss": ll, "auc": 0.78, "o_e": 1.0, "tipin_o_e": tip}
    return mp.build(
        season="2031-32", games=12, goals=80, first="2031-10-07", last="2031-10-09",
        totals={"shots": 5000, "games": 60, "first": "2022-10-07", "last": "2031-10-09"},
        models={"v1.4.1": m(0.2280, 1.04), "v1.4": m(0.2284, 0.93), "v1.3": m(0.2287, 0.91), "v1.2": m(0.2305, 0.8)},
        gaps={p: gap for p in mp.PAIRS}, groups=[(0.01 * i + 0.01, 0.01 * i + 0.012, 100) for i in range(10)],
        segments={k: {"shots": 300, "goals": 30, "xg": 29.0} for k in ("40-60 ft", "60+ ft", "tip-in")})


def main():
    f = 0
    print("Goals vs. predicted")
    f += check("short", "so it came up 70 short, about 2%" in mp.oe_note(3659, 3588.6), mp.oe_note(3659, 3588.6))
    f += check("too many", "so it called for 50 too many, about 1%" in mp.oe_note(3550, 3600.2), mp.oe_note(3550, 3600.2))
    f += check("dead on", "so it's dead on" in mp.oe_note(3600, 3600.4) and mp.oe_so_far(3600, 3600.4) == "It's dead on so far.")
    f += check("under half a percent isn't 'about 0%'", "less than 1%" in mp.oe_note(3610, 3600.0))

    print("Model against model")
    tie = mp.versus("v1.4", "v1.3", 0.22838, 0.22874, (-0.00036, -0.00074, 0.00004), "December 20")
    f += check("zero inside the range is a tie", "so it's a tie" in tie and "v1.4 has the better log loss by 0.00036" in tie, tie)
    f += check("zero on the edge is still a tie", mp.verdict((-0.0002, -0.0004, 0.0)) == "tie" and mp.verdict((0.0002, 0.0, 0.0004)) == "tie")
    new = mp.versus("v1.3", "v1.2", 0.22874, 0.23048, (-0.00174, -0.00236, -0.0011), "December 20")
    f += check("all under zero: the newer one", "v1.3 would still be ahead, by 0.00110 to 0.00236" in new and "tie" not in new, new)
    old = mp.versus("v1.3", "v1.2", 0.2310, 0.2300, (0.001, 0.0004, 0.0016), "December 20")
    f += check("all over zero: the older one", "v1.2 has the better log loss by 0.00100" in old and "v1.2 would still be ahead" in old, old)
    same = mp.versus("v1.4.1", "v1.4", 0.2284, 0.2284, (0.0, -0.0001, 0.0001), "December 20")
    f += check("same number", "the same to five decimals (0.22840)" in same, same)

    print("The rest")
    f += check("tip-ins: closer to 100", mp.tip_note("a", "b", 93, 91).startswith("On tip-ins, a is") and mp.tip_note("a", "b", 112, 91).startswith("On tip-ins, b is"))
    f += check("tip-ins: even", "equally close" in mp.tip_note("a", "b", 104, 96) and "the same" in mp.tip_note("a", "b", 93, 93))
    f += check("inside the luck range", "which is inside" in mp.luck_note(339, 305.4), mp.luck_note(339, 305.4))
    f += check("outside it", "which is outside" in mp.luck_note(345, 305.4) and "which is outside" in mp.luck_note(265, 305.4))
    f += check("group gap: luck", "could just be luck" in mp.group_note(9, 0.1412, 0.1477, 4787))
    f += check("group gap: more than luck", "more than luck usually explains" in mp.group_note(9, 0.1412, 0.1577, 4787))
    f += check("rate: higher, lower, same", ["higher", "lower", "the same"] == [w for r, w in ((7.6, "higher"), (6.9, "lower"), (7.24, "the same")) if w in mp.rate_note(r)])

    print("The JSON and the pages")
    d = json.loads(json.dumps(made_up(), allow_nan=False))
    f += check("nothing highlighted in a tie", d["mark"] == [], d["mark"])
    won = made_up(gap=(-0.0004, -0.0007, -0.0001))["mark"]
    f += check("the better number highlighted otherwise, equal ones not",
               "v13_v12_ll_new" in won and "v13_v12_tip_new" in won and not any("auc" in k or "_oe_" in k for k in won), won)
    for page in ("index.html", "methods.html"):
        html = (ROOT / "site" / page).read_text(encoding="utf-8")
        slots = set(re.findall(r'data-m="(\w+)"', html))
        f += check(f"{page}: all {len(slots)} slots have words", slots and slots <= set(d["text"]), slots - set(d["text"]))
        f += check(f"{page}: slots start empty", len(re.findall(r'data-m="\w+">…<', html)) == len(re.findall(r'data-m="', html)))
        f += check(f"{page}: says so if the numbers don't load", "data-m-error hidden" in html and 'src="model.js"' in html)
    real = ROOT / "site" / "data" / "model_report.json"
    f += check("the published file has the same names", set(json.loads(real.read_text(encoding="utf-8"))["text"]) == set(d["text"]))

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "i.json"
        first = {"generated_at": "mon", "games": 1, "t": (1, 2)}
        f += check("built at: no file yet", keep_if_same(p, first) == first)
        p.write_text(json.dumps(first))
        f += check("built at: same numbers keep the old time", keep_if_same(p, {**first, "generated_at": "tue"})["generated_at"] == "mon")
        f += check("built at: new numbers get the new time", keep_if_same(p, {**first, "generated_at": "tue", "games": 2})["generated_at"] == "tue")

    print("\n" + ("All passed" if not f else f"{f} FAILED"))
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
