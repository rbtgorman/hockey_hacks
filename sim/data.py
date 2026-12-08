"""Game simulator v0, the data: what happened in every regular-season game, per team.

Read-only. For each game and each team (home, away) this collects:

- seconds at each strength, from the shift charts (a shift covers second t when
  start < t <= end). A strength is (own skaters, other side's skaters), only while both
  goalies are on the ice, with 3 to 5 skaters a side: 5v5, 4v4, 3v3, 5v4, 5v3, 4v3, 4v5,
  3v5, 3v4. Seconds with a net empty or odd counts aren't any strength (v0 has no
  empty nets);
- xG (v1.4.1, from shot_xg joined through shot_features_fenwick) and goals at each
  strength, with the strength read off the shift charts at the shot's second;
- power plays drawn, by length (2, 4 or 5 minutes) and by the penalized team's
  strength just before the call (even, power play, short-handed). See power_plays();
- the result: goals per period without empty-net goals, and whether the game went to
  overtime or a shootout.

2026-27 is the test season: load() refuses it unless allow_test=True, and nothing in
steps 1-2 passes that.
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from ingest.db import pg_conn

TEST_SEASON = 20262027
MODEL = "v1.4.1-fenwick"
STATES = ["5v5", "4v4", "3v3", "5v4", "5v3", "4v3", "4v5", "3v5", "3v4"]
S_IDX = {s: i for i, s in enumerate(STATES)}
MIRROR = [S_IDX[f"{s[2]}v{s[0]}"] for s in STATES]          # the other side's view
PP_STATES = [S_IDX[s] for s in ("5v4", "5v3", "4v3")]      # own side has more skaters
SH_STATES = [S_IDX[s] for s in ("4v5", "3v5", "3v4")]
EVEN_STATES = [S_IDX[s] for s in ("5v5", "4v4", "3v3")]
PP_LENGTHS = [2, 4, 5]                                      # minutes: minor, double, major
CONFIRM_AFTER = 10                                          # seconds after the call
CACHE = Path(__file__).resolve().parent / "cache"


def state_code(own: np.ndarray, opp: np.ndarray) -> np.ndarray:
    """Index into STATES for each second, -1 if it isn't one of them."""
    out = np.full(own.shape, -1, dtype=np.int8)
    for s, i in S_IDX.items():
        out[(own == int(s[0])) & (opp == int(s[2]))] = i
    return out


MINOR_LEN, DOUBLE_LEN, MAJOR_LEN = 2, 4, 5
BEFORE_WINDOW = 15                                          # seconds read for "before"
CATS = ["even", "pp", "sh"]                                 # penalized team's strength


def serve(calls, goals, teams, offsets=()):
    """When each counted power play really runs on the ice: [(start, end)] per call.

    calls: (second, penalized team, minutes), in time order. goals: (second, scoring
    team), in time order, shootout goals left out. offsets: (second, team), minors that
    offset an opponent's major (power_plays() step 1): each is a player in the box from
    its second for exactly 2 minutes. It counts when deciding which team has fewer
    players serving, but it never takes one of the two spots, never makes a call wait,
    and a goal never ends it (coincidental penalties leave neither side short-handed).
    The box works as in the NHL, with sim.engine's goal rules (engine._end_one_minor):
    - a team has at most two players serving at once; a third penalty starts when a
      spot frees up;
    - a goal by the team with more skaters (fewer of its players serving) ends the
      penalized team's minor with the least time left, and only the current half of a
      double minor. It never ends a major. A goal at even strength or a short-handed
      goal ends nothing;
    - a goal at a call's second comes before the call.
    A power play still running when the game ends gets the end it would have had.
    """
    n = len(calls)
    start, end, rem = [None] * n, [None] * n, {}
    active = {tm: [] for tm in teams}
    waiting = {tm: [] for tm in teams}
    now = 0.0

    def begin(i, x):
        start[i], rem[i] = x, 60.0 * calls[i][2]
        active[calls[i][1]].append(i)

    def finish(i, x):
        end[i] = x
        tm = calls[i][1]
        active[tm].remove(i)
        if waiting[tm]:
            begin(waiting[tm].pop(0), x)

    def advance(to):
        nonlocal now
        while True:
            act = [(rem[i], i) for tm in teams for i in active[tm]]
            if not act:
                break
            r, i = min(act)
            if now + r > to:
                break
            for j, _ in [(j, 0) for tm in teams for j in active[tm]]:
                rem[j] -= r
            now += r
            finish(i, now)
        if to != np.inf:
            for tm in teams:
                for j in active[tm]:
                    rem[j] -= to - now
            now = float(to)

    events = sorted([(t, 0, k) for k, (t, _) in enumerate(goals)] +
                    [(t, 1, i) for i, (t, _, _) in enumerate(calls)])
    for t, is_call, k in events:
        advance(t)
        if is_call:
            tm = calls[k][1]
            if len(active[tm]) < 2:
                begin(k, float(t))
            else:
                waiting[tm].append(k)
            continue
        scorer = goals[k][1]
        if scorer not in teams:
            continue
        other = teams[1] if scorer == teams[0] else teams[0]
        off = {tm: sum(1 for s, tm2 in offsets if tm2 == tm and s < t < s + 60 * MINOR_LEN) for tm in teams}
        if len(active[scorer]) + off[scorer] >= len(active[other]) + off[other]:
            continue                                     # even or short-handed: ends nothing
        elig = [i for i in active[other] if calls[i][2] != MAJOR_LEN]
        if not elig:
            continue
        i = min(elig, key=lambda j: rem[j])
        if calls[i][2] == DOUBLE_LEN and rem[i] > 120.0:
            rem[i] = 120.0
        else:
            finish(i, float(t))
    advance(np.inf)
    return list(zip(start, end))


def _net(calls, home, away, join_first):
    """One second's calls {team: {player: [minutes]}} -> minutes left per team after netting.

    join_first=True is the rule before review 1b (two minors on one player joined into a
    4-minute first, then netted); False nets first, then joins a player's leftover two
    minors into a 4. Netting takes from the player with the most calls of that length
    first. With join_first=False, a major left on one team against a minor left on the
    other is netted too: the minor offsets the major's first 2 minutes and is dropped,
    and the major stays (one power play for the team that took the minor). Returns
    (minutes left per team, offset minors per team: how many of its players sit out a
    minor that offset an opponent's major).
    """
    per = {tm: {p: sorted(ls) for p, ls in calls[tm].items()} for tm in (home, away)}

    def join():
        for tm in (home, away):
            for ls in per[tm].values():
                while ls.count(2) >= 2:
                    ls.remove(2)
                    ls.remove(2)
                    ls.append(4)

    if join_first:
        join()
    for L in PP_LENGTHS:
        n = min(sum(ls.count(L) for ls in per[tm].values()) for tm in (home, away))
        for tm in (home, away):
            for _ in range(n):
                ls = max(per[tm].values(), key=lambda x: x.count(L))
                ls.remove(L)
    offset = {home: 0, away: 0}
    if not join_first:
        join()
        for tm, ot in ((home, away), (away, home)):
            n = min(sum(ls.count(MAJOR_LEN) for ls in per[tm].values()),
                    sum(ls.count(MINOR_LEN) for ls in per[ot].values()))
            for _ in range(n):
                max(per[ot].values(), key=lambda x: x.count(MINOR_LEN)).remove(MINOR_LEN)
                offset[ot] += 1
    return {tm: [L for ls in per[tm].values() for L in ls] for tm in (home, away)}, offset


def power_plays(pens, h_sk, a_sk, ok, home, away, T, events=None, goals=(), join_first=False):
    """Power plays drawn by (home, away), by length and by the penalized team's strength.

    Returns (drawn, by_strength, unconfirmed): drawn[team] counts power plays the team
    drew by length (2, 4, 5 minutes); by_strength[team] counts them by the penalized
    team's strength just before the call (CATS: even, on a power play, short-handed);
    unconfirmed is the number of calls left after netting that didn't count. If `events`
    is a list, each call left after netting is appended as (second, team that drew it,
    minutes, counted?, penalized team's strength, check landed after a later call?).

    pens: (second, penalized team, minutes, player); goals: (second, scoring team), no
    shootout goals. A power play is a penalty that leaves one side short-handed:
    1. Penalties are taken in time order, one second at a time. Calls at the same second
       are netted: each home call cancels an away call of the same length (fighting
       majors, matching minors). Then two 2-minute minors left on one player are served
       back to back: one 4-minute power play, like a double minor. Then a major left on
       one team against a minor left on the other: the minor offsets the major's first
       2 minutes and doesn't count; the major does. (join_first=True joins before
       netting and has no major-vs-minor step, the rule before review 1b, kept for the
       side-by-side check.)
    2. What's left counts when the shift charts show the penalized team more short-handed
       than it would have been without it. Its skater edge is its skaters minus the
       other side's, read only at seconds with a strength (both goalies in, 3 to 5
       skaters a side, the seconds toi counts), so the extra man on a too-many-men call
       doesn't read as a power play.
       - "Before": its best edge in the BEFORE_WINDOW seconds up to the call's second,
         starting after the previous call (either team) and after the end of the last
         counted power play (either team) that ended before the call. With no readable
         second there, the last readable second at or before the call.
       - "Without the call": "before", adjusted for every counted power play (either
         team) that started or ended from the second "before" was read up to the check
         (serve(): engine goal rules, two in the box at most): +1 for one against this
         team ending or one against the other team starting, -1 for the reverse. For the
         call's own check, serve() also has the call itself and every other call left at
         its second (either team), so a goal by the penalized team after its call is a
         short-handed goal and ends nothing; the call's own time in the box (this team's
         calls at this second) stays out of the adjustment, the other team's calls at
         that second are in it. Minors that offset a major (step 1), at this second or
         earlier, are in serve()'s box for their 2 minutes and in the adjustment the
         same way (+1 for one against this team ending, and so on); they never count as
         power plays.
       - The check: CONFIRM_AFTER seconds after the call; or, if a goal by the drawing
         team or another call comes sooner, the second before it (at least 1 s after
         the call). If the team already has two players serving, all of that is counted
         from when the first of them gets out instead of from the call. If the
         check's second has no strength (a goalie out), the first second after it that
         does, inside the call's window.
       - It counts if the edge at the check is lower than "without the call", once for
         each skater lower (two calls that drop the edge by 1 count once).
    Penalty shots, misconducts and game misconducts never count; they don't change
    the strength.
    """
    drawn = {home: np.zeros(3), away: np.zeros(3)}
    by_strength = {home: np.zeros(3), away: np.zeros(3)}
    unconfirmed = 0
    by_sec = defaultdict(lambda: {home: defaultdict(list), away: defaultdict(list)})
    for t, team, length, player in pens:
        if team in (home, away):
            by_sec[t][team][player if player is not None else ("bench", len(by_sec[t][team]))].append(length)
    call_secs = sorted(by_sec)
    goals = sorted((int(g), tm) for g, tm in goals)
    edge = {home: h_sk.astype(int) - a_sk, away: a_sk.astype(int) - h_sk}
    ok = ok & (h_sk >= 3) & (h_sk <= 5) & (a_sk >= 3) & (a_sk <= 5)      # seconds with a strength
    ok_idx = np.flatnonzero(ok)
    counted = []                                             # (second, penalized team, minutes)
    offsets = []                                             # (second, team): offset minors
    for n_sec, t in enumerate(call_secs):
        left, offset = _net(by_sec[t], home, away, join_first)
        offsets += [(t, tm) for tm in (home, away) for _ in range(offset[tm])]
        if not left[home] and not left[away]:
            continue
        here = [(t, tm, L) for tm in (home, away) for L in sorted(left[tm], reverse=True)]
        served_all = serve(counted + here, goals, (home, away), offsets)
        served, served_here = served_all[:len(counted)], served_all[len(counted):]
        ended = [e for (s, e) in served if e < t]
        prev_call = call_secs[n_sec - 1] if n_sec else -1
        w0 = max(t - BEFORE_WINDOW, prev_call + 1, (max(ended) + 1) if ended else 0, 0)
        tt = min(t, T - 1)
        for team, other in ((home, away), (away, home)):
            if not left[team]:
                continue
            lens = sorted(left[team], reverse=True)
            n_pp, cat, late = 0, None, False
            win = ok_idx[(ok_idx >= w0) & (ok_idx <= tt)]
            if win.size == 0:
                i = np.searchsorted(ok_idx, tt, side="right") - 1
                win = ok_idx[i:i + 1] if i >= 0 else win
            if win.size:
                vals = edge[team][win]
                before = int(vals.max())
                b = int(win[np.flatnonzero(vals == before)[-1]])       # second "before" was read
                cat = 0 if before == 0 else (1 if before > 0 else 2)
                mine = [(s, e) for (s, e), c in zip(served, counted) if c[1] == team]
                serving = [e for s, e in mine if s <= t < e]
                s0 = int(np.ceil(min(serving))) if len(serving) >= 2 else t
                stops = [g for g, tm in goals if tm == other and s0 < g <= s0 + CONFIRM_AFTER]
                stops += [s for s in call_secs if s0 < s <= s0 + CONFIRM_AFTER]
                c = max(min(stops) - 1, s0 + 1) if stops else s0 + CONFIRM_AFTER
                wend = min(s0 + 60 * lens[0], T - 1)
                if c < T and not ok[c]:
                    j = ok_idx[(ok_idx > c) & (ok_idx <= wend)]
                    c = int(j[0]) if j.size else T
                late = c < T and any(t < s <= c for s in call_secs)
                if c < T:
                    spans = [(s, e, 1 if c2[1] == team else -1) for (s, e), c2 in zip(served, counted)]
                    spans += [(s, e, -1) for (s, e), c2 in zip(served_here, here) if c2[1] == other]
                    spans += [(s, s + 60 * MINOR_LEN, 1 if tm == team else -1) for s, tm in offsets]
                    without = before
                    for s, e, sgn in spans:                   # sgn +1: against this team
                        without += sgn * ((b <= e < c) - (b <= s < c))
                    n_pp = min(len(lens), max(without - int(edge[team][c]), 0))
            unconfirmed += len(lens) - n_pp
            for r, L in enumerate(lens):
                if r < n_pp:
                    drawn[other][PP_LENGTHS.index(L)] += 1
                    by_strength[other][cat] += 1
                    counted.append((t, team, L))
                if events is not None:
                    events.append((t, other, L, r < n_pp, CATS[cat] if cat is not None else None, late))
    return drawn, by_strength, unconfirmed


def on_ice_counts(sh, gid, home, away, goalies):
    """Skaters on the ice each second for home and away, both goalies in, and T.

    sh: the game's shift rows (game_id, player_id, team_id, start, end). Index t is
    second t (start < t <= end), for t = 0 .. T-1.
    """
    T = int(sh[:, 4].max()) + 2
    cnt = {}
    for team in (home, away):
        part = sh[sh[:, 2] == team]
        is_g = np.array([(gid, p) in goalies for p in part[:, 1]], bool)
        for kind, m in (("sk", ~is_g), ("g", is_g)):
            d = np.zeros(T + 1, np.int32)
            keep = part[m, 4] > part[m, 3]
            np.add.at(d, part[m][keep, 3] + 1, 1)
            np.add.at(d, part[m][keep, 4] + 1, -1)
            cnt[(team, kind)] = np.cumsum(d)[:T]
    ok = (cnt[(home, "g")] > 0) & (cnt[(away, "g")] > 0)
    return cnt[(home, "sk")], cnt[(away, "sk")], ok, T


def _query(seasons):
    with pg_conn() as conn:
        cur = conn.cursor()
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("""
            SELECT game_id, season, game_date, home_team_id, away_team_id, home_score, away_score
            FROM games WHERE game_type = 2 AND game_state = 'OFF' AND season = ANY(%s)
            ORDER BY game_date, game_id""", (seasons,))
        games = cur.fetchall()
        ids = [g[0] for g in games]
        cur.execute("""SELECT game_id, player_id, team_id, start_seconds, end_seconds
                       FROM shifts WHERE game_id = ANY(%s) ORDER BY game_id""", (ids,))
        shifts = np.array(cur.fetchall(), dtype=np.int64)
        cur.execute("SELECT game_id, player_id FROM game_rosters WHERE position = 'G' AND game_id = ANY(%s)",
                    (ids,))
        goalies = set(cur.fetchall())
        cur.execute("""
            SELECT f.game_id, f.game_seconds, s.shooter_team_id, x.xg, f.is_goal
            FROM shot_features_fenwick f
            JOIN shots s ON s.shot_id = f.shot_id
            JOIN shot_xg x ON x.shot_id = f.shot_id AND x.model_version = %s
            WHERE f.game_id = ANY(%s)""", (MODEL, ids))
        shots = defaultdict(list)
        for g, t, team, xg, goal in cur.fetchall():
            shots[g].append((t, team, xg, goal))
        cur.execute("""
            SELECT game_id, period, period_type, shooter_team_id, empty_net, game_seconds
            FROM shots WHERE event_type = 'goal' AND game_id = ANY(%s)""", (ids,))
        goals = defaultdict(list)
        for g, per, ptype, team, en, secs in cur.fetchall():
            goals[g].append((per, ptype, team, bool(en), secs))
        cur.execute("""
            SELECT game_id, game_seconds, team_id, (raw_details_json->>'duration')::int,
                   raw_details_json->>'typeCode', actor_1_id
            FROM plays_context WHERE event_type = 'penalty' AND game_id = ANY(%s)""", (ids,))
        pens = defaultdict(list)
        for g, t, team, dur, code, player in cur.fetchall():
            if code in ("MIN", "BEN", "MAJ", "MAT") and dur in PP_LENGTHS:
                pens[g].append((t, team, dur, player))
    return games, shifts, goalies, shots, goals, pens


def goal_seconds(gl):
    """(second, scoring team) for a game's goals from _query, shootout goals left out."""
    return [(secs, team) for per, ptype, team, en, secs in gl if ptype != "SO" and secs is not None]


def build(seasons):
    games, shifts, goalies, shots, goals, pens = _query(seasons)
    n = len(games)
    out = dict(
        game_id=np.zeros(n, np.int64), season=np.zeros(n, np.int64),
        date=np.zeros(n, "datetime64[D]"), team=np.zeros((n, 2), np.int64),
        toi=np.zeros((n, 2, len(STATES))), xgf=np.zeros((n, 2, len(STATES))),
        gf=np.zeros((n, 2, len(STATES))), ppd=np.zeros((n, 2, 3)), ppd_cat=np.zeros((n, 2, 3)),
        length=np.zeros(n), goals_period=np.zeros((n, 2, 4)), en_goals=np.zeros((n, 2)),
        final=np.zeros((n, 2)), went_ot=np.zeros(n, bool), went_so=np.zeros(n, bool),
        home_won=np.zeros(n, bool), has_shifts=np.ones(n, bool),
    )
    issues = defaultdict(int)
    starts = np.searchsorted(shifts[:, 0], [g[0] for g in games])
    ends = np.searchsorted(shifts[:, 0], [g[0] for g in games], side="right")
    for k, (gid, season, date, home, away, hs, as_) in enumerate(games):
        out["game_id"][k], out["season"][k], out["date"][k] = gid, season, np.datetime64(date)
        out["team"][k] = (home, away)
        out["final"][k] = (hs, as_)
        out["home_won"][k] = hs > as_
        gl = goals.get(gid, [])
        out["went_so"][k] = any(x[1] == "SO" for x in gl)
        out["went_ot"][k] = out["went_so"][k] or any(x[1] == "OT" for x in gl)
        for per, ptype, team, en, _secs in gl:
            if ptype == "SO":
                continue
            side = 0 if team == home else 1
            if en:
                out["en_goals"][k, side] += 1
            else:
                out["goals_period"][k, side, min(per, 4) - 1] += 1
        sh = shifts[starts[k]:ends[k]]
        if len(sh) == 0:
            out["has_shifts"][k] = False
            issues["game with no shifts"] += 1
            continue
        out["length"][k] = int(sh[:, 4].max())
        h_sk, a_sk, ok, T = on_ice_counts(sh, gid, home, away, goalies)
        st_home = np.where(ok, state_code(h_sk, a_sk), -1)
        st_away = np.where(ok, state_code(a_sk, h_sk), -1)
        for side, st in ((0, st_home), (1, st_away)):
            v = st[st >= 0]
            out["toi"][k, side] = np.bincount(v, minlength=len(STATES))
        for t, team, xg, goal in shots.get(gid, []):
            if team not in (home, away):
                issues["shot team not in game"] += 1
                continue
            side = 0 if team == home else 1
            s = (st_home if side == 0 else st_away)[min(int(t), T - 1)]
            if s < 0:
                continue
            out["xgf"][k, side, s] += xg
            out["gf"][k, side, s] += bool(goal)
        drawn, by_cat, unconf = power_plays(pens.get(gid, []), h_sk, a_sk, ok, home, away, T,
                                            goals=goal_seconds(gl))
        out["ppd"][k, 0], out["ppd"][k, 1] = drawn[home], drawn[away]
        out["ppd_cat"][k, 0], out["ppd_cat"][k, 1] = by_cat[home], by_cat[away]
        issues["calls not confirmed by the shift chart"] += unconf
    return out, dict(issues)


def load(seasons, allow_test=False, refresh=False):
    """Per-game data for these seasons (cached in sim/cache/, which git ignores)."""
    seasons = sorted(seasons)
    if TEST_SEASON in seasons and not allow_test:
        raise ValueError("2026-27 is the test season; steps 1-2 never load it.")
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"games_{'_'.join(map(str, seasons))}.pkl"
    if path.exists() and not refresh:
        with open(path, "rb") as f:
            return pickle.load(f)
    data = build(seasons)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return data
