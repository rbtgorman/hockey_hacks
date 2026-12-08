"""Read-only check: why does simulator v0 play fewer power-play minutes than real games?

The smoke test had 4.30 simulated power-play minutes per team-game against 4.66 on the
shift charts. This breaks the gap down. Build seasons only (2023-24 to 2025-26), regular
season; 2026-27 is never loaded.

METHOD
------
1. Real seconds, from the shift charts exactly as sim/data.py reads them (a shift covers
   second t when start < t <= end; a strength needs both goalies in and 3-5 skaters a
   side). A team is on a power play in a second when it has more skaters (5v4, 5v3,
   4v3). Regulation is seconds 1-3600; the rest is overtime.
2. Counted power plays: the calls sim.data.power_plays() counts (the rule after review
   step 4, goals passed in as build() does), with their second and length. Each one's window is the
   seconds t+1 .. t+60*minutes after the call. A power play that ends early on a goal
   still gets its full window, so "outside every window" is a strict test.
3. Real length of a counted power play: the team's power-play seconds inside the union
   of its windows, divided by the number of counted power plays (regulation calls,
   regulation seconds).
4. Power-play seconds outside every counted window, split into runs of consecutive
   seconds: short runs (under 10 s) and long ones. Long runs are sorted by what's
   nearby: a call that power_plays() didn't count (netted away or not confirmed) with
   the run inside its window, or nothing.
5. Line-change timing: a slow change can read as 4 skaters for a second (a fake power
   play for the other side) or as 6 (thrown out, not any strength). Seconds with both
   goalies in and a side on 6 skaters are counted for scale.
6. Penalty-call rates by the penalized team's strength: the ones the engine gets. Counted
   calls by the strength power_plays() gives each one (its "before": the best skater edge
   in the 15 s up to the call), over the seconds sim.ratings.league() divides by
   (strength_secs(), overtime included), pooled over the three seasons from the cache.
   Beside them, the same for regulation only, and the 2026-11-18 numbers (old rule,
   strength at the last readable second at or before the call, regulation). Then why
   the two readings differ: every counted call by power_plays()'s reading and by the
   2026-11-18 one (the last second with both goalies in and 3-5 skaters a side), and
   which are too-many-men calls.
7. Simulated side: one middle setting from step 2's grid (H 40, K5 10, Kst 15, keep 0.5),
   1,000 simulations a game, regulation only (the engine doesn't simulate overtime time).
   Power-play minutes and power plays drawn per team-game; average simulated length =
   minutes / power plays drawn. Third penalties the engine drops are counted too.
8. Third penalties that wait: serve() on all of a game's counted calls; a call waits when
   it starts after its second. Minutes added: the drawing team's real power-play seconds
   while it's served, and how many of those serve() has as a power play only because of
   it (the same calls without the ones that waited).
9. Counted calls whose window (t+1 .. t+60*minutes) has no second with the drawing team
   ahead in skaters and both goalies in.

Writes results/checks/sim_pp_time.txt.
Run: .venv/bin/python -m diagnostics.check_sim_pp_time
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from diagnostics.sim_pp_rule_old import power_plays as old_power_plays
from sim import data as SD
from sim.ratings import strength_secs

BUILD = [20232024, 20242025, 20252026]
REG = 3600
SHORT_RUN = 10
OUT = Path(__file__).resolve().parent.parent / "results" / "checks" / "sim_pp_time.txt"


def runs(mask):
    """(start, length) of each run of True in a 1-d bool array."""
    if not mask.any():
        return []
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    s = np.flatnonzero(d == 1)
    e = np.flatnonzero(d == -1)
    return list(zip(s, e - s))


def too_many_men(seasons):
    """(game, second, team) of every too-many-men call."""
    from ingest.db import pg_conn
    with pg_conn() as conn:
        cur = conn.cursor()
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("""SELECT p.game_id, p.game_seconds, p.team_id
                       FROM plays_context p JOIN games g USING (game_id)
                       WHERE p.event_type = 'penalty' AND g.game_type = 2 AND g.season = ANY(%s)
                         AND p.raw_details_json->>'descKey' LIKE 'too-many%%'""", (seasons,))
        return set(cur.fetchall())


def real_side(seasons):
    games, shifts, goalies, _shots, goals_q, pens = SD._query(seasons)
    starts = np.searchsorted(shifts[:, 0], [g[0] for g in games])
    ends = np.searchsorted(shifts[:, 0], [g[0] for g in games], side="right")
    tmm = too_many_men(seasons)
    pp_idx = set(SD.PP_STATES)
    A = Counter()
    by_len = Counter()             # lone counted PPs by length: n, real seconds
    long_runs = Counter()
    long_secs = Counter()
    run_hist = Counter()
    n_team_games = 0
    call_n, call_secs = Counter(), Counter()
    X = dict(cross=Counter(), why=Counter(), waits=[], none=[])
    for k, (gid, season, date, home, away, hs, as_) in enumerate(games):
        sh = shifts[starts[k]:ends[k]]
        if len(sh) == 0:
            continue
        n_team_games += 2
        h_sk, a_sk, ok, T = SD.on_ice_counts(sh, gid, home, away, goalies)
        ev = []
        SD.power_plays(pens.get(gid, []), h_sk, a_sk, ok, home, away, T, events=ev,
                       goals=SD.goal_seconds(goals_q.get(gid, [])))
        ev_old = []
        old_power_plays(pens.get(gid, []), h_sk, a_sk, ok, home, away, T, events=ev_old)
        extras(X, gid, home, away, h_sk, a_sk, ok, T, pens.get(gid, []),
               SD.goal_seconds(goals_q.get(gid, [])), ev, ev_old, tmm)
        sec = np.arange(T)
        reg = (sec >= 1) & (sec <= REG)
        six = ok & ((h_sk == 6) | (a_sk == 6))
        A["no_strength_reg"] += int((reg & ~(ok & (h_sk >= 3) & (h_sk <= 5) & (a_sk >= 3) & (a_sk <= 5))).sum())
        A["six_reg"] += int((six & reg).sum())
        A["six_ot"] += int((six & ~reg & (sec > REG)).sum())
        for team, own, opp in ((home, h_sk, a_sk), (away, a_sk, h_sk)):
            st = np.where(ok, SD.state_code(own, opp), -1)
            pp = np.isin(st, list(pp_idx))
            A["pp_reg"] += int((pp & reg).sum())
            A["pp_ot"] += int((pp & (sec > REG)).sum())
            for c, states in (("even", SD.EVEN_STATES), ("pp", SD.PP_STATES), ("sh", SD.SH_STATES)):
                call_secs[c] += int((np.isin(st, states) & reg).sum())
            for t, tm, L, c, cat, _late in ev:     # calls against `team`: drawn by the other
                if tm != team and c and t < REG:
                    call_n[cat] += 1
            counted = [(t, L) for t, tm, L, c, *_ in ev if tm == team and c]
            other = [(t, L) for t, tm, L, c, *_ in ev if tm == team and not c]
            A["n_counted_reg"] += sum(t < REG for t, _ in counted)
            A["n_counted_ot"] += sum(t >= REG for t, _ in counted)
            A["n_uncounted"] += len(other)
            win = np.zeros(T, bool)
            for t, L in counted:
                win[t + 1:min(T, t + 1 + 60 * L)] = True
            A["pp_in_win_reg"] += int((pp & win & reg).sum())
            # lone regulation power plays: no other call for either side in the window
            for t, L in counted:
                if t + 60 * L > REG:
                    continue
                if any(t2 != t and t <= t2 <= t + 60 * L for t2, *_ in ev) or \
                        sum(t2 == t for t2, tm, _, c, *_ in ev if tm == team and c) > 1:
                    continue
                w = slice(t + 1, t + 1 + 60 * L)
                by_len[(L, "n")] += 1
                by_len[(L, "secs")] += int(pp[w].sum())
                first_off = np.flatnonzero(~pp[w])
                # seconds from the call to the first non-power-play second after it began
                on = np.flatnonzero(pp[w])
                if on.size:
                    after = first_off[first_off > on[0]]
                    by_len[(L, "first_run")] += int((after[0] if after.size else 60 * L) - on[0])
                    by_len[(L, "start_delay")] += int(on[0])
                    by_len[(L, "n_on")] += 1
            near = np.zeros(T, bool)
            for t, L in other:
                near[t + 1:min(T, t + 1 + 60 * L)] = True
            outside = pp & ~win
            for s, n in runs(outside):
                where = "reg" if s <= REG else "ot"
                if n < SHORT_RUN:
                    A[f"short_runs_{where}"] += 1
                    A[f"short_secs_{where}"] += n
                    run_hist[n] += 1
                else:
                    kind = "uncounted call" if near[s:s + n].mean() > 0.5 else "no call"
                    long_runs[(where, kind)] += 1
                    long_secs[(where, kind)] += n
    return A, by_len, long_runs, long_secs, run_hist, n_team_games, call_n, call_secs, X


def extras(X, gid, home, away, h_sk, a_sk, ok, T, pens, goals, ev, ev_old, tmm):
    """Sections 6 (why the readings differ), 8 (waiting penalties) and 9 (no power play)."""
    by_sec = defaultdict(lambda: {home: defaultdict(list), away: defaultdict(list)})
    for t, tm, Ln, pl in pens:
        if tm in (home, away):
            by_sec[t][tm][pl if pl is not None else ("bench", len(by_sec[t][tm]))].append(Ln)
    offsets = []
    for t in sorted(by_sec):
        off = SD._net(by_sec[t], home, away, False)[1]
        offsets += [(t, tm) for tm in (home, away) for _ in range(off[tm])]
    other = {home: away, away: home}
    calls = [(t, other[tm], L) for t, tm, L, c, *_ in ev if c]
    goals = sorted((int(g), tm) for g, tm in goals)
    served = SD.serve(calls, goals, (home, away), offsets)
    n_old = Counter((t, tm) for t, tm, L, c in ev_old if c)
    sk = {home: h_sk.astype(int), away: a_sk.astype(int)}
    good_idx = np.flatnonzero(ok & (h_sk >= 3) & (h_sk <= 5) & (a_sk >= 3) & (a_sk <= 5))
    side = {home: "home", away: "away"}
    for t, tm, L, c, cat, _late in ev:
        if not c:
            continue
        new = n_old[(t, tm)] <= 0
        n_old[(t, tm)] -= 1
        pen = other[tm]
        e = sk[pen] - sk[tm]
        i = np.searchsorted(good_idx, min(t, T - 1), side="right") - 1
        at = None if i < 0 else int(e[good_idx[i]])
        read = "none" if at is None else ("even" if at == 0 else "pp" if at > 0 else "sh")
        X["cross"][(cat, read, "new" if new else "old")] += 1
        if cat == "pp" and read != "pp":
            X["why"]["too many men" if (gid, t, pen) in tmm else "other"] += 1
        w = (ok & (sk[tm] > sk[pen]))[t + 1:t + 1 + 60 * L]
        if not w.any():
            lo = max(t - 5, 0)
            out = []
            for x in range(lo, min(T, t + 60 * L + 5)):
                v = f"{sk[home][x]}v{sk[away][x]}" if ok[x] else "noG"
                if out and out[-1][0] == v:
                    out[-1][1] += 1
                else:
                    out.append([v, 1])
            near = sorted([(g - t, f"goal {side.get(x, '?')}") for g, x in goals if -130 <= g - t <= 60 * L] +
                          [(p[0] - t, f"penalty {side.get(p[1], '?')} {p[2]}") for p in pens
                           if -130 <= p[0] - t <= 60 * L])
            X["none"].append((gid, t, side[tm], L, cat, new, T - 2, " ".join(f"{v}:{n}" for v, n in out),
                              "; ".join(f"{d:+d}s {x}" for d, x in near)))
    late = [i for i, (s0, _) in enumerate(served) if s0 > calls[i][0]]
    if late:
        kept = [i for i in range(len(calls)) if i not in late]
        less = SD.serve([calls[i] for i in kept], goals, (home, away), offsets)

        def ahead(spans, idx, tm):
            n = np.zeros(T, int)
            for (s0, x), i in zip(spans, idx):
                n[int(np.ceil(s0)) + 1:max(int(np.ceil(min(x, T - 1))) + 1, 0)] += 1 if calls[i][1] != tm else -1
            return n > 0
        marks = {tm: np.zeros(T, bool) for tm in (home, away)}
        for i in late:
            t, pen, L = calls[i]
            tm = other[pen]
            s0, x = served[i]
            sp = np.zeros(T, bool)
            sp[int(np.ceil(s0)) + 1:int(np.ceil(min(x, T - 1))) + 1] = True
            real = ok & (sk[tm] > sk[pen]) & sp & ~marks[tm]
            marks[tm] |= sp
            extra = real & ~ahead(less, kept, tm)
            X["waits"].append((gid, t, side[tm], L, s0 - t, s0 >= T - 2, int(real.sum()), int(extra.sum())))


def sim_side():
    from sim import pick as P
    P.setup()
    dropped = [0]
    add = P.E._add_penalty

    def counting(rem, kind, rows, team, kinds):
        dropped[0] += int((rem[rows, team] > 0).all(axis=1).sum())
        add(rem, kind, rows, team, kinds)

    P.E._add_penalty = counting
    o = P.run_setting(40, 0.5, 10, 15, 1_000, track_time=True)
    P.E._add_penalty = add
    toi = o["toi"]
    pp = toi[:, SD.PP_STATES].sum() + toi[:, SD.MIRROR][:, SD.PP_STATES].sum()
    n_tg = 2 * toi.shape[0]
    return pp / n_tg / 60, o["pp_drawn"].sum() / n_tg, P.D, P.BUILD_IDX, dropped[0] / 1_000 / n_tg


def main():
    A, by_len, long_runs, long_secs, run_hist, n_tg, call_n, call_secs, X = real_side(BUILD)
    sim_min, sim_n, D, BI, sim_dropped = sim_side()
    real_ppd_cache = D["ppd"][BI].sum(axis=2).mean()
    L = []
    w = L.append
    w("SIMULATOR v0: POWER-PLAY TIME, SIMULATED VS. REAL (read-only check)")
    w("=" * 88)
    w(f"Regular season 2023-24 to 2025-26, {n_tg // 2:,} games with shift charts "
      f"({n_tg:,} team-games). 2026-27 not loaded.")
    w("Simulated: H 40, K5 10, Kst 15, keep 0.5, 1,000 simulations a game, regulation only.")
    w("")
    m = lambda secs: secs / n_tg / 60
    w("1. POWER-PLAY MINUTES PER TEAM-GAME")
    w(f"  Real, regulation + overtime     {m(A['pp_reg'] + A['pp_ot']):.3f}  (what step 2's report compared against)")
    w(f"  Real, regulation only           {m(A['pp_reg']):.3f}")
    w(f"  Real, overtime only             {m(A['pp_ot']):.3f}  (mostly 4-on-3)")
    w(f"  Simulated, regulation           {sim_min:.3f}")
    w("")
    w("2. POWER PLAYS PER TEAM-GAME")
    w(f"  Counted calls, all              {(A['n_counted_reg'] + A['n_counted_ot']) / n_tg:.3f}  "
      f"(sim cache: {real_ppd_cache:.3f})")
    w(f"  Counted calls, regulation       {A['n_counted_reg'] / n_tg:.3f}")
    w(f"  Counted calls, overtime         {A['n_counted_ot'] / n_tg:.3f}")
    w(f"  Simulated, regulation           {sim_n:.3f}  (includes any dropped as a third penalty)")
    off = A["no_strength_reg"] / (n_tg / 2) / REG
    w(f"  Regulation seconds at no strength (nearly all a goalie out): {100 * off:.1f}%. Calls then are in the engine's")
    w(f"  call rates but the seconds aren't, and the engine plays all 60 minutes at a strength:")
    w(f"  real regulation calls / {1 - off:.3f} = {A['n_counted_reg'] / n_tg / (1 - off):.3f}. Simulated minutes at the real count: "
      f"about {sim_min * A['n_counted_reg'] / n_tg / sim_n:.3f}")
    w(f"  Calls left after netting that weren't counted: {A['n_uncounted'] / n_tg:.3f} per team-game")
    w("")
    w("3. AVERAGE LENGTH OF A POWER PLAY (minutes)")
    real_len = A["pp_in_win_reg"] / max(A["n_counted_reg"], 1) / 60
    w(f"  Real, regulation: power-play seconds inside counted windows / counted calls  {real_len:.3f}")
    w(f"  Simulated: power-play minutes / power plays drawn                          {sim_min / sim_n:.3f}")
    w("  Lone regulation power plays (no other call in the window), real:")
    for Ln in SD.PP_LENGTHS:
        n = by_len[(Ln, "n")]
        if not n:
            continue
        non = max(by_len[(Ln, "n_on")], 1)
        w(f"    {Ln}-minute: {n:6,} calls, {by_len[(Ln, 'secs')] / n / 60:.3f} min of power play each; "
          f"first second on the power play {by_len[(Ln, 'start_delay')] / non:.1f} s after the call, "
          f"first unbroken run {by_len[(Ln, 'first_run')] / non / 60:.3f} min")
    w("")
    w("4. REAL POWER-PLAY SECONDS OUTSIDE EVERY COUNTED POWER PLAY (minutes per team-game)")
    w(f"  Short runs (under {SHORT_RUN} s), regulation: {A['short_runs_reg'] / n_tg:.3f} runs, "
      f"{m(A['short_secs_reg']):.3f} min")
    w(f"  Short runs (under {SHORT_RUN} s), overtime:   {A['short_runs_ot'] / n_tg:.3f} runs, "
      f"{m(A['short_secs_ot']):.3f} min")
    for (where, kind), n in sorted(long_runs.items()):
        w(f"  Long runs, {where:3s}, {kind:15s} {n:6,} runs ({n / n_tg:.3f} per team-game), "
          f"{m(long_secs[(where, kind)]):.3f} min, {long_secs[(where, kind)] / n:.0f} s each")
    w("  Short runs by length (s): " + ", ".join(f"{s}: {run_hist[s]:,}" for s in range(1, SHORT_RUN)))
    w("")
    w("5. LINE-CHANGE TIMING SCALE")
    w(f"  Seconds with both goalies in and a side on 6 skaters (thrown out): "
      f"{A['six_reg'] / (n_tg / 2) / 60:.3f} min a game in regulation, "
      f"{A['six_ot'] / (n_tg / 2) / 60:.3f} in overtime")
    w("")
    w("6. PENALTY CALLS AGAINST A TEAM, BY ITS STRENGTH (the engine's rates, three seasons pooled)")
    n3, s3 = D["ppd_cat"][BI].sum(axis=(0, 1)), strength_secs(D["toi"][BI]).sum(axis=(0, 1))
    rn = np.array([call_n[c] for c in SD.CATS], float)
    rs = np.array([call_secs[c] for c in SD.CATS], float)
    r3, rr = n3 / s3 * 3600, rn / rs * 3600
    o3, oo = n3.sum() / s3.sum() * 3600, rn.sum() / rs.sum() * 3600
    w("                       calls  team-hours  per 60  x overall | regulation only: calls, per 60, x | 2026-11-18: per 60, x")
    for c, lab in enumerate(("even strength", "on the power play", "short-handed")):
        w(f"  {lab:18s} {n3[c]:8,.0f} {s3[c] / 3600:11,.0f} {r3[c]:7.2f} {r3[c] / o3:10.2f} | "
          f"{rn[c]:21,.0f} {rr[c]:8.2f} {rr[c] / oo:5.2f} | {(2.98, 2.08, 0.97)[c]:15.2f} {(1.08, 0.76, 0.35)[c]:5.2f}")
    w(f"  overall            {n3.sum():8,.0f} {s3.sum() / 3600:11,.0f} {o3:7.2f} {'':10s} | {rn.sum():21,.0f} {oo:8.2f}")
    w("  Counted calls by power_plays()'s reading (rows) and the 2026-11-18 reading, as of the")
    w("  call (columns: even / power play / short-handed); in brackets, calls the old rule didn't count:")
    for c, lab in zip(SD.CATS, ("even", "power play", "short-handed")):
        cell = []
        for r in SD.CATS:
            new = sum(v for k, v in X["cross"].items() if k[:3] == (c, r, "new"))
            cell.append(f"{new + sum(v for k, v in X['cross'].items() if k[:3] == (c, r, 'old')):,} ({new})")
        w(f"    {lab:13s} " + " / ".join(cell))
    w("  Read as power play by power_plays() but not the 2026-11-18 way: " +
      ", ".join(f"{k} {v}" for k, v in X["why"].most_common()))
    w("    (the extra man is on the shift chart, 6v5 with both goalies in, so 'before' reads +1)")
    base = sum(v for k, v in X["cross"].items() if k[1] == "pp")
    w(f"    with the 2026-11-18 reading: {base:,} calls, {base / s3[1] * 3600:.2f} per 60, {base / s3[1] * 3600 / o3:.2f} x overall")
    w("")
    w("7. WHERE THE GAP GOES")
    w(f"  Real (reg + OT) minus simulated: {m(A['pp_reg'] + A['pp_ot']) - sim_min:+.3f} min per team-game")
    w(f"    overtime power play                 {m(A['pp_ot']):+.3f}")
    w(f"    regulation short runs (<{SHORT_RUN} s)       {m(A['short_secs_reg']):+.3f}")
    reg_long = sum(v for (wh, _), v in long_secs.items() if wh == "reg")
    w(f"    regulation long runs outside        {m(reg_long):+.3f}")
    w(f"    rest (regulation, inside windows)   "
      f"{m(A['pp_in_win_reg']) - sim_min:+.3f}  (= real counted-PP time minus simulated)")
    w("")
    w("8. THIRD PENALTIES THAT WAIT FOR A BOX SPOT (the engine drops them)")
    W = X["waits"]
    w(f"  Counted calls that waited: {len(W)} of {A['n_counted_reg'] + A['n_counted_ot']:,}; "
      f"never started before the game ended: {sum(x[5] for x in W)}")
    if W:
        wt = [x[4] for x in W if not x[5]]
        w(f"  Wait, the ones that started: mean {np.mean(wt):.0f} s, median {np.median(wt):.0f}, longest {max(wt):.0f}")
        w(f"  Real power-play time while they're served: {sum(x[6] for x in W) / 60:.1f} min in all "
          f"({m(sum(x[6] for x in W)):.4f} per team-game); that's only a power play because of them: "
          f"{sum(x[7] for x in W) / 60:.1f} min ({m(sum(x[7] for x in W)):.4f} per team-game)")
    w(f"  Simulated calls dropped as a third penalty: {sim_dropped:.4f} per team-game "
      f"(real calls that waited: {len(W) / n_tg:.4f})")
    for gid, t, sd, Ln, wait, never, real, extra in W:
        w(f"    game {gid} second {t}, {Ln}-min drawn by {sd}: waited {wait:.0f} s{' (never started)' if never else ''}, "
          f"{real} s of power play, {extra} s only because of it")
    w("")
    w("9. COUNTED CALLS WITH NO REAL POWER PLAY IN THEIR WINDOW")
    w(f"  {len(X['none'])}, of them not counted by the old rule: {sum(x[5] for x in X['none'])}")
    for gid, t, sd, Ln, cat, new, end, s, near in X["none"]:
        w(f"  game {gid} second {t}, {Ln}-min drawn by {sd}, penalized team {cat}, "
          f"{'newly counted' if new else 'counted by the old rule too'}, shifts end at {end}")
        w(f"     ice from 5 s before (home v away): {s}")
        w(f"     {near}")
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
