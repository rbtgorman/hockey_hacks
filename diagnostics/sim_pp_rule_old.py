"""The power-play counting rule from before simulator review step 4, frozen for comparisons.

sim.data.power_plays() as it was up to commit 5ffe9f3: penalties in database order, two
minors on one player joined into a 4 before netting, and a call counted when the
penalized team's edge 10-30 s after the call is lower than at the last second with both
goalies in at or before it. Used by diagnostics/check_sim_counting.py (old vs new side by
side) and diagnostics/check_sim_scrums.py (review 1b, which was run on this rule).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from sim.data import CONFIRM_AFTER, PP_LENGTHS


def power_plays(pens, h_sk, a_sk, ok, home, away, T, events=None):
    """Power plays drawn by (home, away), by length, and the calls that didn't count.

    If `events` is a list, each call left after netting is appended to it as
    (second, team that drew it, minutes, counted?), for diagnostics.

    A power play is a penalty that leaves one side short-handed. Steps:
    1. Two 2-minute minors on one player at the same second are served back to back:
       one 4-minute power play, like a double minor.
    2. Calls at the same game second are netted: each home call cancels an away call of
       the same length (fighting majors, matching minors).
    3. What's left counts only if the shift charts show it: the penalized team's skater
       edge (its skaters minus the other side's) is lower CONFIRM_AFTER to 30 seconds
       after the call than just before it, both times with both goalies in. "Just
       before" is the last such second at or before the call, so a delayed penalty
       with the goalie pulled is read from before the extra skater came on. A call
       that drops the edge by 1 counts once even if two players went in.
    Penalty shots, misconducts and game misconducts never count; they don't change
    the strength.
    """
    drawn = {home: np.zeros(3), away: np.zeros(3)}
    unconfirmed = 0
    by_sec = defaultdict(lambda: {home: defaultdict(list), away: defaultdict(list)})
    for t, team, length, player in pens:
        if team in (home, away):
            by_sec[t][team][player if player is not None else ("bench", len(by_sec[t][team]))].append(length)
    edge = {home: h_sk.astype(int) - a_sk, away: a_sk.astype(int) - h_sk}
    ok_idx = np.flatnonzero(ok)
    for t, calls in by_sec.items():
        left = {}
        for team in (home, away):
            lens = []
            for player, ls in calls[team].items():
                ls = sorted(ls)
                while ls.count(2) >= 2:                  # two minors at once: one 4-minute
                    ls.remove(2)
                    ls.remove(2)
                    ls.append(4)
                lens += ls
            left[team] = lens
        for L in PP_LENGTHS:
            n = min(left[home].count(L), left[away].count(L))
            for _ in range(n):
                left[home].remove(L)
                left[away].remove(L)
        for team, other in ((home, away), (away, home)):
            if not left[team]:
                continue
            i = np.searchsorted(ok_idx, min(t, T - 1), side="right") - 1
            j = np.searchsorted(ok_idx, t + CONFIRM_AFTER, side="left")
            if i < 0 or j >= len(ok_idx) or ok_idx[j] > t + 30:
                n_pp = 0
            else:
                drop = edge[team][ok_idx[i]] - edge[team][ok_idx[j]]
                n_pp = min(len(left[team]), max(int(drop), 0))
            unconfirmed += len(left[team]) - n_pp
            for r, L in enumerate(sorted(left[team], reverse=True)):
                if r < n_pp:
                    drawn[other][PP_LENGTHS.index(L)] += 1
                if events is not None:
                    events.append((t, other, L, r < n_pp))
    return drawn, unconfirmed
