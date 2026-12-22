"""The words and numbers about the season in progress on the model tab and How it works.

model/report_test_to_date.py hands its results to build(), which writes
site/data/model_report.json: {"text": {name: words}, "mark": [names], "groups": [...]}.
The pages hold empty slots (data-m="name") and site/model.js fills them, so nothing about
the season is typed into a page. Every sentence picks its wording from the numbers:

    goals vs. predicted   short / too many / dead on, by the rounded goals shown
    model vs. model       a tie when the log loss gap's 95% range (game resamples) includes
                          zero; ahead or behind only when the whole range is on one side
    tip-ins               whichever shown number is closer to 100, or equally close
    highlighted cells     the better number, only when that pair of models isn't a tie
    inside or outside     the luck range, at the decimals shown
    this season's rate    higher / lower / the same as the four seasons before, one decimal

Nothing says how old the season is, how it will turn out, or why a number moved.
Standard library only, so CI can test it with made-up numbers (tests/test_model_page.py).
"""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "site" / "data" / "model_report.json"
PAST_RATE = 7.2            # goals per 100 unblocked shots, 2022-23 to 2025-26 (34,398 / 479,131)
SHORT = {"v1.4.1-fenwick": "v1.4.1", "v1.4-fenwick": "v1.4", "v1.3-fenwick": "v1.3", "v1.2-fenwick": "v1.2"}
PAIRS = [("v1.4.1", "v1.4"), ("v1.4", "v1.3"), ("v1.3", "v1.2")]     # newer, older


def day(d: str, year: bool = False) -> str:
    x = date.fromisoformat(d)
    return f"{x:%B} {x.day}" + (f", {x.year}" if year else "")


def n0(v) -> str:
    return f"{round(v):,}"


def off_by(goals: int, xg: float) -> tuple[int, str]:
    """Goals off (as shown, both rounded) and about what percent that is."""
    gap = goals - round(xg)
    pct = round(100 * abs(gap) / xg)
    return gap, f"about {pct}%" if pct else "less than 1%"


def oe_note(goals, xg) -> str:
    gap, pct = off_by(goals, xg)
    end = ("so it's dead on" if gap == 0 else f"so it came up {n0(gap)} short, {pct}" if gap > 0
           else f"so it called for {n0(-gap)} too many, {pct}")
    return f"It called for {n0(xg)} goals and there were {n0(goals)}, {end}. 1.00 would be dead on."


def oe_so_far(goals, xg) -> str:
    gap, pct = off_by(goals, xg)
    return ("It's dead on so far." if gap == 0 else f"It's {n0(gap)} goals short so far, {pct}." if gap > 0
            else f"It's called for {n0(-gap)} goals too many so far, {pct}.")


def rate_note(rate_pct: float) -> str:
    r = round(rate_pct, 1)
    if r == PAST_RATE:
        return "That's the same as over the four full seasons before it."
    return f"That's {'higher' if r > PAST_RATE else 'lower'} than the {PAST_RATE}% over the four full seasons before it."


def verdict(gap) -> str:
    """'tie', 'new' or 'old': who's ahead. gap = (new - old, low, high) in log loss, lower is better."""
    _, lo, hi = (round(v, 5) for v in gap)
    return "new" if hi < 0 else "old" if lo > 0 else "tie"


def versus(new, old, ll_new, ll_old, gap, through) -> str:
    """Two sentences: who has the better log loss, then whether the gap means anything."""
    a, b = f"{ll_new:.5f}", f"{ll_old:.5f}"
    if a == b:
        first = f"Through {through}, their log losses are the same to five decimals ({a})."
    else:
        lead, first_ll, other_ll = (new, a, b) if ll_new < ll_old else (old, b, a)
        first = f"Through {through}, {lead} has the better log loss by {abs(float(a) - float(b)):.5f} ({first_ll} vs. {other_ll})."
    lo, hi = round(gap[1], 5), round(gap[2], 5)
    v = verdict(gap)
    if v == "tie":
        side = lambda x, who: f"{who} ahead by {abs(x):.5f}" if x else "dead even"
        return (f"{first} With a different set of games, that could land anywhere from {side(lo, new)} "
                f"to {side(hi, old)}, so it's a tie.")
    near, far = sorted((abs(lo), abs(hi)))
    return (f"{first} With a different set of games, {new if v == 'new' else old} would still be ahead, by "
            f"{near:.5f} to {far:.5f}, so that's more than luck usually explains.")


def tie_words(new, old, gap) -> str:
    v = verdict(gap)
    return "so far it's a tie" if v == "tie" else f"so far {new if v == 'new' else old} is ahead by more than luck usually explains"


def tip_note(new, old, a: int, b: int) -> str:
    if a == b:
        return f"On tip-ins, they're the same: {a} goals for every 100 expected."
    da, db = abs(a - 100), abs(b - 100)
    if da == db:
        return f"On tip-ins, they're equally close to 100 ({a} and {b})."
    return f"On tip-ins, {new if da < db else old} is closer to 100 ({new} {a}, {old} {b})."


def group_note(k: int, pred: float, actual: float, n: int) -> str:
    """The biggest gap, and whether luck covers it (1.96 standard errors in that group)."""
    gap, luck = abs(pred - actual) * 100, 196 * math.sqrt(pred * (1 - pred) / n)
    end = (f"Luck alone can move that group by up to about {luck:.2f} points, so " +
           ("this gap could just be luck." if round(gap, 2) <= round(luck, 2) else
            "this is more than luck usually explains, though with ten groups one can land outside by chance."))
    return (f"The biggest gap is in group {k} of 10, counting up from the worst chances: {pred * 100:.2f}% predicted, "
            f"{actual * 100:.2f}% went in, {gap:.2f} percentage points apart. {end}")


def luck_note(goals: int, xg: float) -> str:
    oe, luck = 100 * goals / xg, 196 / math.sqrt(xg)
    inside = round(abs(oe - 100), 1) <= round(luck, 1)
    return (f"From 40 to 60 feet it expected {n0(xg)} goals, so luck covers {100 - luck:.1f} to {100 + luck:.1f}. "
            f"The number there is {oe:.1f}, which is {'inside' if inside else 'outside'} it.")


def build(season, games, goals, totals, first, last, models, gaps, groups, segments) -> dict:
    """Plain numbers in, what the pages show out.

    season    '2026-27'
    totals    whole table: {"shots", "games", "first", "last"} (dates as ISO text)
    models    {"v1.4.1": {"n", "xg", "log_loss", "auc", "o_e", "tipin_o_e"}, ...}
    gaps      {("v1.4.1", "v1.4"): (gap, low, high), ...} in log loss, newer minus older
    groups    ten (mean predicted, actual rate, shots), worst chances first
    segments  {"40-60 ft": {"shots", "goals", "xg"}, "60+ ft": ..., "tip-in": ...}, the live model's
    """
    live = models["v1.4.1"]
    n, xg, through = live["n"], live["xg"], day(last)
    rate = 100 * goals / n
    k = max(range(len(groups)), key=lambda i: abs(groups[i][0] - groups[i][1]))
    per_group = n0(round(n / 10, -1))
    tips = {m: round(100 * v["tipin_o_e"]) for m, v in models.items()}
    oe100 = lambda s: round(100 * segments[s]["goals"] / segments[s]["xg"])
    t = {
        "season": season, "shots": n0(n), "games": n0(games), "first": day(first), "last": through,
        "last_year": day(last, True), "all_games": n0(totals["games"]), "all_shots": n0(totals["shots"]),
        "all_first": day(totals["first"], True), "all_last": day(totals["last"], True),
        "rate": f"{rate:.1f}%", "one_in": f"{n0(n / goals)}", "rate_sum": f"{n0(goals)} ÷ {n0(n)} = {rate:.1f}%",
        "rate_note": rate_note(rate),
        "oe": f"{live['o_e']:.2f}", "oe_note": oe_note(goals, xg), "oe_so_far": oe_so_far(goals, xg),
        "oe_sum": f"{n0(goals)} goals ÷ {n0(xg)} predicted = {live['o_e']:.2f}", "oe_3": f"{live['o_e']:.3f}",
        "auc": f"{live['auc']:.3f}", "auc_pct": f"{100 * live['auc']:.0f}%",
        "auc_list": ", ".join(f"{m} {v['auc']:.4f}" for m, v in models.items()),
        "auc_v14_v13": f"{models['v1.4']['auc']:.4f} and {models['v1.3']['auc']:.4f}",
        "miss": f"{abs(groups[k][0] - groups[k][1]) * 100:.2f}", "group_size": per_group,
        "group_note": group_note(k + 1, *groups[k]),
        "ll_list": ", ".join(f"{m} {v['log_loss']:.4f}" for m, v in models.items()),
        "seg_list": (f"Shots from 40 to 60 feet {oe100('40-60 ft')} ({n0(segments['40-60 ft']['shots'])} shots), "
                     f"shots from 60+ feet {oe100('60+ ft')} ({n0(segments['60+ ft']['shots'])} shots), "
                     f"tip-ins {oe100('tip-in')} ({n0(segments['tip-in']['shots'])} shots)."),
        "tip_old": f"v1.3 has tip-ins at {tips['v1.3']} and v1.2 at {tips['v1.2']}",
        "luck_note": luck_note(segments["40-60 ft"]["goals"], segments["40-60 ft"]["xg"]),
    }
    mark = []
    for new, old in PAIRS:
        p, a, b = f"{new}_{old}_".replace(".", ""), models[new], models[old]
        cells = {"ll": (f"{a['log_loss']:.4f}", f"{b['log_loss']:.4f}"), "auc": (f"{a['auc']:.3f}", f"{b['auc']:.3f}"),
                 "oe": (f"{a['o_e']:.2f}", f"{b['o_e']:.2f}"), "tip": (str(tips[new]), str(tips[old]))}
        for row, (x, y) in cells.items():
            t[p + row + "_new"], t[p + row + "_old"] = x, y
            # The better one is highlighted, but only when log loss says it isn't a tie.
            score = {"ll": lambda v: -float(v), "auc": float, "oe": lambda v: -round(abs(float(v) - 1), 2),
                     "tip": lambda v: -abs(int(v) - 100)}[row]
            if score(x) != score(y) and verdict(gaps[(new, old)]) != "tie":
                mark.append(p + row + ("_new" if score(x) > score(y) else "_old"))
        t[p + "note"] = versus(new, old, a["log_loss"], b["log_loss"], gaps[(new, old)], through)
        t[p + "tie"] = tie_words(new, old, gaps[(new, old)])
        t[p + "tips"] = tip_note(new, old, tips[new], tips[old])
    return {"text": t, "mark": mark, "groups": [[round(p, 6), round(r, 6), int(c)] for p, r, c in groups]}


def write(**kw) -> None:
    OUT.write_text(json.dumps(build(**kw), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.name}")
