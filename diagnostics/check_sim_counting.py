"""Read-only check: the old and new power-play counting rules side by side (review step 4).

Build seasons only (2023-24 to 2025-26), regular season; 2026-27 is never loaded. Same
penalties, goals and shift charts as sim/data.py.

METHOD
------
Three versions of sim.data.power_plays() on every game:
  old   the rule before step 4 (diagnostics/sim_pp_rule_old.py)
  new1  the new counting rule, netting as before (two minors on one player joined into
        a 4 first, then netted)
  new2  the new counting rule with the case A fix (net first, then join)
1. old vs new1. Calls left after netting are the same in both, so each call is matched
   by game, second, drawing team and length. Newly counted calls are split by the
   drawing team's real power-play seconds in the call's window (seconds t+1 .. t+60*min
   with both goalies in and more skaters): 10+, 1-9, none. The ones that match review
   1b's list (alone at their second, regulation, 10+ power-play seconds) are sorted by
   1b's kinds; review 1b predicted about 207 newly counted (its 220 less the 13 "other"
   and "starts more than 30 s after"), about 0 with no power-play time, about 0 dropped.
   Every newly counted call with no power-play time and every dropped call is listed
   with the ice and the goals and calls around it.
2. new1 vs new2 (the case A fix): seconds whose output changes, and the counted power
   plays by length before and after.
3. new2 (the rule as it stands: case A, fix A in general form, fix B, F1, F2) against
   the old rule: review 1b's list (calls the old rule missed, alone at their second,
   regulation, 10+ s of real power play, kinds 1-7) and how many new2 counts; seconds
   with a major on one team against a minor on the other (the major should count, the
   minor never); calls the old rule counted that new2 doesn't, matched by second and
   drawing team (so case A's 4 -> 2 minutes isn't a drop); power plays per team-game;
   and checks that land after a later call (goalie out moves the check past the next
   call, which isn't in serve() for that check), listed, no fix.

Writes results/checks/sim_counting.txt.
Run: .venv/bin/python -m diagnostics.check_sim_counting
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from diagnostics.sim_pp_rule_old import power_plays as old_power_plays
from sim import data as SD

BUILD = [20232024, 20242025, 20252026]
REG = 3600
OUT = Path(__file__).resolve().parent.parent / "results" / "checks" / "sim_counting.txt"
KINDS = {
    1: "power-play goal at the call's second",
    2: "power-play goal 1-10 s after the call",
    3: "called team already 2 down or at 3 (penalty waits for a box spot)",
    4: "another call 1-30 s later",
    5: "edge already down before the call, nothing counted explains it (shift chart early)",
    6: "earlier power play runs out within 10 s of the call",
    7: "no second with both goalies in 10-30 s after the call",
    8: "drawing team's power play starts more than 30 s after the call",
    9: "other",
}
MAX_LISTED = 40


def ice(h, a, ok, t0, t1):
    out = []
    for t in range(max(t0, 0), min(t1, len(h))):
        s = f"{h[t]}v{a[t]}" if ok[t] else "noG"
        if out and out[-1][0] == s:
            out[-1][1] += 1
        else:
            out.append([s, 1])
    return " ".join(f"{s}:{n}" for s, n in out)


def all_calls():
    """Every penalty call (second, team, code, minutes) per game, for the listings."""
    from ingest.db import pg_conn
    with pg_conn() as conn:
        cur = conn.cursor()
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("""SELECT p.game_id, p.game_seconds, p.team_id, p.raw_details_json->>'typeCode',
                              p.raw_details_json->>'duration'
                       FROM plays_context p JOIN games g USING (game_id)
                       WHERE p.event_type = 'penalty' AND g.game_type = 2 AND g.season = ANY(%s)""", (BUILD,))
        C = defaultdict(list)
        for g, t, team, code, dur in cur.fetchall():
            C[g].append((t, team, code, dur))
    return C


def kind_1b(t, tm, L, ev_old, P, goals, calls, own, opp, ok):
    """Review 1b's kind for a call the old rule missed (same order of tests as 1b)."""
    okb = np.flatnonzero(ok[:t + 1])
    pre = (int(own[okb[-1]]), int(opp[okb[-1]])) if okb.size else (5, 5)
    already = pre[0] > pre[1]
    prev = [t2 + 60 * L2 - t for t2, tm2, L2, c2 in ev_old if tm2 == tm and c2 and t2 < t <= t2 + 60 * L2]
    left = min(prev) if prev else -1
    g_dr = [s2 for s2, tm2 in goals if tm2 == tm]
    later = [s2 for s2, _, code, _ in calls if 0 < s2 - t <= 30 and code in ("MIN", "BEN", "MAJ", "MAT")]
    pp = ok & (own > opp)
    wpp = pp[t + 1:t + 1 + 60 * L]
    first_pp = int(np.flatnonzero(wpp)[0]) + 1 if wpp.any() else 10 ** 6
    if t in g_dr:
        return 1
    if any(0 < g - t <= 10 for g in g_dr):
        return 2
    if already and (pre[0] - pre[1] >= 2 or pre[1] <= 3):
        return 3
    if later:
        return 4
    if already and left < 0:
        return 5
    if already and left <= 10:
        return 6
    if not ok[t + SD.CONFIRM_AFTER:t + 31].any():
        return 7
    if first_pp > 30:
        return 8
    return 9


def main():
    games, shifts, goalies, _s, goals_q, pens = SD._query(BUILD)
    CALLS = all_calls()
    st = np.searchsorted(shifts[:, 0], [g[0] for g in games])
    en = np.searchsorted(shifts[:, 0], [g[0] for g in games], side="right")
    C = Counter()
    newly = Counter()                 # PP-time bucket -> calls
    kinds = Counter()
    listed = defaultdict(list)        # "none" / "1-9" / "dropped" -> examples
    fixA = Counter()
    fixA_ex = []
    by_len = {v: Counter() for v in ("old", "new1", "new2")}
    by_cat = {v: Counter() for v in ("new1", "new2")}
    n_games = 0
    k3 = Counter()
    k3_left, k3_drop, k3_late, k3_mvm = [], [], [], []
    for k, (gid, season, date, home, away, *_r) in enumerate(games):
        sh = shifts[st[k]:en[k]]
        if len(sh) == 0:
            continue
        n_games += 1
        h, a, ok, T = SD.on_ice_counts(sh, gid, home, away, goalies)
        P = pens.get(gid, [])
        gl = SD.goal_seconds(goals_q.get(gid, []))
        ev = {"old": [], "new1": [], "new2": []}
        old_power_plays(P, h, a, ok, home, away, T, events=ev["old"])
        SD.power_plays(P, h, a, ok, home, away, T, events=ev["new1"], goals=gl, join_first=True)
        SD.power_plays(P, h, a, ok, home, away, T, events=ev["new2"], goals=gl, join_first=False)
        for v, e in ev.items():
            for x in e:
                if x[3]:
                    by_len[v][x[2]] += 1
                    if v != "old":
                        by_cat[v][x[4]] += 1
        side = lambda x: "home" if x == home else "away"

        def context(t):
            lines = [f"{s2 - t:+5d}s goal {side(tm)}" for s2, tm in gl if abs(s2 - t) <= 130]
            lines += [f"{s2 - t:+5d}s penalty {side(tm)} {code} {dur}" for s2, tm, code, dur in CALLS[gid]
                      if abs(s2 - t) <= 130]
            return sorted(lines, key=lambda x: int(x.split("s")[0]))

        # 1. old vs new1
        cnt = {v: Counter() for v in ("old", "new1")}
        tot = {v: Counter() for v in ("old", "new1")}
        for v in cnt:
            for x in ev[v]:
                key = (x[0], x[1], x[2])
                tot[v][key] += 1
                cnt[v][key] += x[3]
        if tot["old"] != tot["new1"]:
            C["games where the calls left after netting differ (should be 0)"] += 1
        C["calls left after netting"] += sum(tot["old"].values())
        C["counted, old"] += sum(cnt["old"].values())
        C["counted, new"] += sum(cnt["new1"].values())
        for key in tot["old"]:
            t, tm, L = key
            d = cnt["new1"][key] - cnt["old"][key]
            own, opp = (h, a) if tm == home else (a, h)
            pp_secs = int((ok & (own > opp))[t + 1:t + 1 + 60 * L].sum())
            bucket = "10+" if pp_secs >= 10 else ("1-9" if pp_secs else "none")
            if d > 0:
                newly[bucket] += d
                alone = sum(p[0] == t for p in P) == 1
                if bucket == "10+" and alone and t < REG:
                    kinds[kind_1b(t, tm, L, ev["old"], P, gl, CALLS[gid], own, opp, ok)] += d
                else:
                    why = "not alone at its second" if not alone else ("overtime" if t >= REG else "")
                    newly[(bucket, why or "regulation, alone")] += d
                if bucket != "10+":
                    listed[bucket].append((gid, t, side(tm), L, pp_secs, ice(h, a, ok, t - 20, t + 60 * L + 10),
                                           context(t)))
            elif d < 0:
                newly["dropped"] += -d
                listed["dropped"].append((gid, t, side(tm), L, pp_secs, ice(h, a, ok, t - 20, t + 60 * L + 10),
                                          context(t)))
        # 3. new2 against the old rule and the prediction
        c2 = Counter()
        for x in ev["new2"]:
            c2[(x[0], x[1])] += x[3]
            if x[5]:
                k3_late.append((gid, x[0], side(x[1]), x[2], x[3]))
        co = Counter()
        for x in ev["old"]:
            co[(x[0], x[1])] += x[3]
        for key, n_old in co.items():
            if c2[key] < n_old:
                k3_drop.append((gid, key[0], side(key[1]), n_old, c2[key]))
        for x in ev["new2"]:
            k3["counted"] += x[3]
            k3["counted, regulation"] += x[3] and x[0] < REG
        for t, tm, L, c in ev["old"]:
            if c or t >= REG or sum(p[0] == t for p in P) > 1:
                continue
            own, opp = (h, a) if tm == home else (a, h)
            if int((ok & (own > opp))[t + 1:t + 1 + 60 * L].sum()) < 10:
                continue
            kd = kind_1b(t, tm, L, ev["old"], P, gl, CALLS[gid], own, opp, ok)
            if kd <= 7:
                k3["1b list, kinds 1-7"] += 1
                if c2[(t, tm)]:
                    k3["  counted by new2"] += 1
                else:
                    k3_left.append((gid, t, side(tm), KINDS[kd]))
        by_sec = defaultdict(lambda: {home: defaultdict(list), away: defaultdict(list)})
        for t, tm, Ln, pl in P:
            if tm in (home, away):
                by_sec[t][tm][pl if pl is not None else ("bench", len(by_sec[t][tm]))].append(Ln)
        for t, calls_t in by_sec.items():
            _left, off = SD._net(calls_t, home, away, False)
            for tm in (home, away):                  # tm took the minor, so tm draws the major
                if off[tm]:
                    maj = sum(x[3] for x in ev["new2"] if x[0] == t and x[1] == tm and x[2] == 5)
                    k3["major vs minor seconds"] += 1
                    k3["  major counted"] += maj > 0
                    k3["  minor counted"] += sum(x[3] for x in ev["new2"] if x[0] == t and x[1] != tm and x[2] == 2)
                    if not maj:
                        k3_mvm.append((gid, t, ice(h, a, ok, t - 3, t + 30)))
        # 2. new1 vs new2 (case A fix)
        e1 = defaultdict(list)
        e2 = defaultdict(list)
        for x in ev["new1"]:
            e1[x[0]].append((x[1], x[2], x[3]))
        for x in ev["new2"]:
            e2[x[0]].append((x[1], x[2], x[3]))
        for t in sorted(set(e1) | set(e2)):
            a1, a2 = sorted(e1[t]), sorted(e2[t])
            if a1 != a2:
                fixA["seconds that change"] += 1
                c1 = sorted((side(tm), L) for tm, L, c in a1 if c)
                c2 = sorted((side(tm), L) for tm, L, c in a2 if c)
                if c1 != c2:
                    fixA["seconds where the counted power plays change"] += 1
                    fixA[("counted", tuple(f"{s} {L}" for s, L in c1), tuple(f"{s} {L}" for s, L in c2))] += 1
                    if len(fixA_ex) < 6:
                        fixA_ex.append((gid, t, c1, c2, ice(h, a, ok, t - 3, t + 300)))

    L = []
    w = L.append
    w("SIMULATOR v0: OLD AND NEW POWER-PLAY COUNTING RULES SIDE BY SIDE (read-only check)")
    w("=" * 88)
    w(f"Regular season 2023-24 to 2025-26, {n_games:,} games with shift charts. 2026-27 not loaded.")
    w("")
    w("1. OLD RULE VS NEW RULE, NETTING AS BEFORE (two minors on one player joined first)")
    w("  Note (2026-12-02): new1 now also has F1 and F2. F2 puts the other team's calls at the")
    w("  same second into each check, so where both teams have calls left after the old netting")
    w("  (a major vs a minor, no fix B here; 2+2 on one player vs 2+2 on two, case A) each cancels")
    w("  the other's edge drop and both count: that's most of the 'no real power play' and")
    w("  'not alone' calls below. new1 is no longer the counting rule alone; that run (2026-12-01,")
    w("  201 / 3 / 1) is in git at 1b2c424. Section 3 is the rule as it stands.")
    for key in ("calls left after netting", "counted, old", "counted, new",
                "games where the calls left after netting differ (should be 0)"):
        w(f"  {key}: {C[key]:,}")
    w(f"  Newly counted, with 10+ s of real power play in the call's window: {newly['10+']}")
    w(f"    of them, review 1b's list (alone at their second, regulation): {sum(kinds.values())}")
    for kd, lab in KINDS.items():
        if kinds[kd]:
            w(f"      {kd} {lab}: {kinds[kd]}")
    for (b, why), n in sorted((k2, v) for k2, v in newly.items() if isinstance(k2, tuple) and k2[0] == "10+"):
        w(f"    {why}: {n}")
    w(f"  Newly counted, with 1-9 s of real power play: {newly['1-9']}")
    w(f"  Newly counted, with no real power play: {newly['none']}")
    w(f"  Dropped (counted by the old rule, not the new): {newly['dropped']}")
    w("  Counted power plays by length (2 / 4 / 5 min):")
    for v in ("old", "new1"):
        w(f"    {v:5s} {by_len[v][2]:,} / {by_len[v][4]:,} / {by_len[v][5]:,}")
    for bucket, title in (("none", "NEWLY COUNTED, NO REAL POWER PLAY"), ("1-9", "NEWLY COUNTED, 1-9 s OF POWER PLAY"),
                          ("dropped", "DROPPED")):
        if not listed[bucket]:
            continue
        w("")
        w(f"  {title} (ice from 20 s before the call, home v away: seconds; then goals and calls, "
          f"seconds from the call){' (first ' + str(MAX_LISTED) + ')' if len(listed[bucket]) > MAX_LISTED else ''}")
        for gid, t, tm, Ln, pps, s, ctx in listed[bucket][:MAX_LISTED]:
            w(f"  game {gid} second {t}, {Ln}-min call drawn by {tm}, {pps} s of power play in its window")
            w(f"     ice: {s}")
            for line in ctx:
                w(f"     {line}")
    w("")
    w("2. THE CASE A FIX (net first, then join a player's leftover two minors), new rule both times")
    w(f"  Seconds whose output changes: {fixA['seconds that change']}")
    w(f"  Seconds where the counted power plays change: {fixA['seconds where the counted power plays change']}")
    for k2, n in sorted(((k2, v) for k2, v in fixA.items() if isinstance(k2, tuple)), key=lambda x: -x[1]):
        w(f"    counted {', '.join(k2[1]) or 'nothing'} -> {', '.join(k2[2]) or 'nothing'}: {n}")
    w("  Counted power plays by length (2 / 4 / 5 min):")
    for v in ("new1", "new2"):
        w(f"    {v:5s} {by_len[v][2]:,} / {by_len[v][4]:,} / {by_len[v][5]:,}  (total {sum(by_len[v].values()):,})")
    w("  Counted power plays by the penalized team's strength before the call (even / pp / short-handed):")
    for v in ("new1", "new2"):
        w(f"    {v:5s} {by_cat[v]['even']:,} / {by_cat[v]['pp']:,} / {by_cat[v]['sh']:,}")
    for gid, t, c1, c2, s in fixA_ex:
        w(f"  e.g. game {gid} second {t}: {c1} -> {c2}")
        w(f"       ice from 3 s before: {s}")
    w("")
    w("3. THE RULE AS IT STANDS (new2: case A, fixes A and B, F1, F2) AGAINST THE OLD RULE")
    w(f"  Review 1b's list, kinds 1-7: {k3['1b list, kinds 1-7']}, counted by new2: {k3['  counted by new2']}")
    for gid, t, tm, kd in k3_left:
        w(f"    left: game {gid} second {t}, drawn by {tm} ({kd})")
    w(f"  Major on one team vs a minor on the other at one second: {k3['major vs minor seconds']}; "
      f"major counted {k3['  major counted']}, minor counted {k3['  minor counted']}")
    for gid, t, s in k3_mvm:
        w(f"    major not counted: game {gid} second {t}, ice from 3 s before: {s}")
    w(f"  Counted by the old rule, not by new2 (matched by second and drawing team): {len(k3_drop)}")
    for gid, t, tm, n_old, n_new in k3_drop:
        w(f"    game {gid} second {t}, drawn by {tm}: old {n_old}, new2 {n_new}")
    n_tg = 2 * n_games
    w(f"  Power plays per team-game: old {by_len['old'].total() / n_tg:.3f}, new2 {k3['counted'] / n_tg:.3f} "
      f"(regulation calls only: {k3['counted, regulation'] / n_tg:.3f})")
    w(f"  Checks that land after a later call: {len(k3_late)}, counted {sum(x[4] for x in k3_late)}")
    for gid, t, tm, Ln, c in k3_late:
        w(f"    game {gid} second {t}, {Ln}-min call drawn by {tm}, {'counted' if c else 'not counted'}")
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
