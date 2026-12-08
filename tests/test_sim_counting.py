"""Test sim/data.py's power-play counting rule (power_plays() and serve()) on made-up games.

No database: every game here is a made-up shift-chart summary (skaters a side each
second, both goalies in or not), penalties and goals. One test for each kind of call the
rule catches (review 1b's kinds), the ones that must stay uncounted, the case A netting,
a major against a minor, and the owner's fixes F1 (offset minors are in the box) and F2
(a call's own check knows about the call). Needs numpy; runs in CI's reporting-tests job.

Run: .venv/bin/python tests/test_sim_counting.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim.data import power_plays, serve

H, A = 1, 2                                   # home and away team ids
T = 3700


def ice(*spans):
    """Skaters each second: 5v5 with both goalies in, except spans (from, to, home, away),
    seconds from..to inclusive; home or away None = a goalie out (not readable)."""
    h, a, ok = np.full(T, 5), np.full(T, 5), np.ones(T, bool)
    for t0, t1, hs, as_ in spans:
        if hs is None or as_ is None:
            ok[t0:t1 + 1] = False
            h[t0:t1 + 1] = 6 if hs is None else hs
            a[t0:t1 + 1] = 6 if as_ is None else as_
        else:
            h[t0:t1 + 1], a[t0:t1 + 1] = hs, as_
    return h, a, ok


def drawn(pens, spans, goals=(), join_first=False):
    """Power plays drawn by (home, away), each as [2-min, 4-min, 5-min] counts."""
    h, a, ok = ice(*spans)
    d, _cat, _u = power_plays(pens, h, a, ok, H, A, T, goals=goals, join_first=join_first)
    return [int(x) for x in d[H]], [int(x) for x in d[A]]


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    return ok


def main():
    f = 0
    ONE = ([1, 0, 0], [0, 0, 0])              # home drew one 2-minute power play
    NONE = ([0, 0, 0], [0, 0, 0])

    print("A plain call")
    got = drawn([(1000, A, 2, 21)], [(1001, 1120, 5, 4)])
    f += not check("a minor that puts a team short-handed counts", got == ONE, str(got))

    print("The strength a call is read at")
    # Too many men on away: 5v6 with both goalies in just before the call, even strength.
    for name, spans in (("a 6v5 second with both goalies in before the call (too many men)", [(995, 1000, 5, 6)]),
                        ("7v5 too", [(992, 999, 5, 7), (1000, 1000, 5, 6)]),
                        ("6v5 through the whole 15 s window", [(980, 1000, 5, 6)])):
        h, a, ok = ice(*spans, (1001, 1120, 5, 4))
        d, cat, _u = power_plays([(1000, A, 2, 21)], h, a, ok, H, A, T)
        f += not check(f"{name}: one power play, read as even strength",
                       d[H].tolist() == [1, 0, 0] and cat[H].tolist() == [1, 0, 0], str(cat[H].tolist()))
    # A real power play for away still reads as one (the test above can fail).
    h, a, ok = ice((900, 1000, 4, 5), (1001, 1019, 4, 4), (1020, 1120, 5, 4))
    d, cat, _u = power_plays([(899, H, 2, 11), (1000, A, 2, 21)], h, a, ok, H, A, T)
    f += not check("a call against a team on its own power play reads as power play",
                   cat[H].tolist() == [0, 1, 0], str(cat[H].tolist()))
    # The check too: home has an extra man on the ice by mistake at 1010, not a power play.
    got = drawn([(1000, A, 2, 21)], [(1010, 1010, 6, 5)])
    f += not check("6v5 at the check's second, 5v5 otherwise: stays uncounted", got == NONE, str(got))

    print("Kinds the rule catches (review 1b)")
    # 1. Power-play goal at the call's second: away is already short (minor at 900); a
    #    delayed call on away, home scores at 1000: the goal ends the first minor, the
    #    new one is served.
    got = drawn([(900, A, 2, 21), (1000, A, 2, 22)], [(901, 1000, 5, 4), (1001, 1120, 5, 4)],
                goals=[(1000, H)])
    f += not check("power-play goal at the call's second", got == ([2, 0, 0], [0, 0, 0]), str(got))
    # 2. Goal 1-10 s after the call ends it: only 4 s of power play.
    got = drawn([(1000, A, 2, 21)], [(1001, 1004, 5, 4)], goals=[(1004, H)])
    f += not check("power-play goal 1-10 s after the call", got == ONE, str(got))
    # 3. The earlier power play runs out 5 s after the call.
    got = drawn([(880, A, 2, 21), (995, A, 2, 22)], [(881, 995, 5, 4), (996, 1000, 5, 3), (1001, 1115, 5, 4)])
    f += not check("earlier power play runs out within 10 s", got == ([2, 0, 0], [0, 0, 0]), str(got))
    # 4. Goalie pulled 5-25 s after the call (home pulls it on the power play).
    got = drawn([(1000, A, 2, 21)], [(1001, 1004, 5, 4), (1005, 1025, None, 4), (1026, 1120, 5, 4)])
    f += not check("goalie pulled at the check: the first second with both goalies in", got == ONE, str(got))
    # 5. Shift chart early: 5-on-4 shows 5 s before the call.
    got = drawn([(1000, A, 2, 21)], [(995, 1120, 5, 4)])
    f += not check("shift chart early (best edge in the 15 s before)", got == ONE, str(got))
    # 6. Waiting for a box spot: two away minors running, a third waits until the first ends.
    got = drawn([(900, A, 2, 21), (910, A, 2, 22), (950, A, 2, 23)],
                [(901, 910, 5, 4), (911, 1030, 5, 3), (1031, 1140, 5, 4)])
    f += not check("third penalty waits for a box spot", got == ([3, 0, 0], [0, 0, 0]), str(got))
    # 7. Another call 5 s later (home), 4-on-4 from then.
    got = drawn([(1000, A, 2, 21), (1005, H, 2, 11)],
                [(1001, 1005, 5, 4), (1006, 1120, 4, 4), (1121, 1125, 4, 5)])
    f += not check("another call soon after: both count", got == ([1, 0, 0], [1, 0, 0]), str(got))

    print("Must stay uncounted")
    got = drawn([(1000, A, 2, 21)], [])
    f += not check("a call that changes nothing on the ice", got == NONE, str(got))
    got = drawn([(880, H, 2, 11), (1003, A, 2, 21)], [(881, 1000, 4, 5)])
    f += not check("the same call right after the team's own power play ends",
                   got == ([0, 0, 0], [1, 0, 0]), str(got))
    got = drawn([(880, H, 2, 11), (995, A, 2, 21)], [(881, 1000, 4, 5)])
    f += not check("a call that changes nothing, a few seconds before the other team's penalty runs out",
                   got == ([0, 0, 0], [1, 0, 0]), str(got))

    print("Delayed penalty, goalie out across the whole window")
    # Away's minor ran out at 1000; home's goalie out 985-1010; call at 1010. "Before" falls
    # back to second 984 (during away's earlier power play); the adjustment for that
    # power play ending makes it count.
    got = drawn([(880, A, 2, 21), (1010, A, 2, 22)],
                [(881, 984, 5, 4), (985, 1010, None, 5), (1011, 1130, 5, 4)])
    f += not check("goalie out across the window after the team's earlier power play ran out: counts",
                   got == ([2, 0, 0], [0, 0, 0]), str(got))

    print("Netting (case A) and a major against a minor")
    pens = [(1000, A, 2, 21), (1000, A, 2, 21), (1000, H, 2, 11)]
    got = drawn(pens, [(1001, 1120, 5, 4)])
    f += not check("2+2 on one player vs a 2 on the other team: one 2-minute power play", got == ONE, str(got))
    got = drawn(pens, [(1001, 1120, 5, 4)], join_first=True)
    f += not check("  (the old order, join first, gave the 4-minute one)", got[0][1] == 1, str(got))
    got = drawn([(1000, A, 2, 21), (1000, A, 2, 21)], [(1001, 1240, 5, 4)])
    f += not check("2+2 alone: one 4-minute power play", got == ([0, 1, 0], [0, 0, 0]), str(got))
    got = drawn([(1000, A, 5, 21), (1000, H, 2, 11)], [(1001, 1120, 4, 4), (1121, 1300, 5, 4)])
    f += not check("a major vs a minor at one second: the major counts once, the minor doesn't",
                   got == ([0, 0, 1], [0, 0, 0]), str(got))

    print("F1: minors that offset a major are in the box")
    # Away major + home minor at 1000 (4-on-4 to 1120). Home minor at 1115: 3-on-4 for 5 s,
    # then 4-on-4 as the offset minor runs out. The later call counts.
    got = drawn([(1000, A, 5, 21), (1000, H, 2, 11), (1115, H, 2, 12)],
                [(1001, 1115, 4, 4), (1116, 1120, 3, 4), (1121, 1235, 4, 4), (1236, 1300, 5, 4)])
    f += not check("an offset minor running out during a later call's check: the later call counts",
                   got == ([0, 0, 1], [1, 0, 0]), str(got))
    # serve(): home has the offset minor and a minor, away the major: home is 3 v away's 4,
    # so an away goal is a power-play goal and ends home's minor (never the offset one).
    out = serve([(1000, A, 5), (1010, H, 2)], [(1050, A)], (H, A), offsets=[(1000, H)])
    f += not check("serve(): an offset minor counts when deciding who has fewer in the box",
                   out[1] == (1010.0, 1050.0), str(out))
    out = serve([(1000, A, 5), (1010, H, 2)], [(1050, A)], (H, A))
    f += not check("  (without it, the same goal ends nothing)", out[1] == (1010.0, 1130.0), str(out))

    print("F2: a call's own check knows about the call")
    # Home minor at 900 (away power play); away minor at 950 (4-on-4); away scores at 955
    # at 4-on-4: ends nothing, home's minor keeps running to 1020, then home's power play.
    got = drawn([(900, H, 2, 11), (950, A, 2, 21)],
                [(901, 950, 4, 5), (951, 1020, 4, 4), (1021, 1070, 5, 4)], goals=[(955, A)])
    f += not check("a call against a team on its own power play, then its own goal at 4-on-4: counts",
                   got == ([1, 0, 0], [1, 0, 0]), str(got))
    out = serve([(900, H, 2), (950, A, 2)], [(955, A)], (H, A))
    f += not check("  and the other team's minor keeps running", out[0] == (900.0, 1020.0), str(out))

    print(f"\n{'All passed' if f == 0 else f'{f} FAILED'}")
    return f


if __name__ == "__main__":
    sys.exit(main())
