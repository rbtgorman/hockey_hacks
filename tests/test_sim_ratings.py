"""Leak test for sim/ratings.py and sim/elo.py: a game's numbers use only earlier dates.

Made-up games, no database. Everything on or after a cut-off date is scrambled; every
game on or before that date must get exactly the same league numbers, team totals and
Elo chance as before (same-day games must not see each other). Also: with a goalie out for
part of a game, an average team's expected calls still add up to the league's. Needs numpy; runs in
CI's reporting-tests job.

Run: .venv/bin/python tests/test_sim_ratings.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim import elo as EL
from sim import ratings as R
from sim.data import S_IDX, STATES


def fake_games(seed):
    rng = np.random.default_rng(seed)
    teams = np.arange(1, 9)
    rows = []
    day = np.datetime64("2022-10-01")
    for season, start in ((20222023, 0), (20232024, 365), (20242025, 730)):
        for k in range(120):
            date = day + start + k // 4                 # four games a day
            h, a = rng.choice(teams, 2, replace=False)
            rows.append((season, date, h, a))
    n = len(rows)
    S = len(STATES)
    d = dict(
        game_id=np.arange(n), season=np.array([r[0] for r in rows]),
        date=np.array([r[1] for r in rows], "datetime64[D]"),
        team=np.array([(r[2], r[3]) for r in rows]),
        toi=rng.uniform(0, 3000, (n, 2, S)), xgf=rng.uniform(0, 3, (n, 2, S)),
        gf=rng.integers(0, 3, (n, 2, S)).astype(float), ppd=rng.integers(0, 4, (n, 2, 3)).astype(float),
        ppd_cat=rng.integers(0, 4, (n, 2, 3)).astype(float),
        length=rng.uniform(28000, 30000, n), goals_period=np.zeros((n, 2, 4)), en_goals=np.zeros((n, 2)),
        final=np.zeros((n, 2)), went_ot=rng.random(n) < 0.2, went_so=rng.random(n) < 0.07,
        home_won=rng.random(n) < 0.55, has_shifts=np.ones(n, bool),
    )
    return d


def scramble(d, cut, seed):
    rng = np.random.default_rng(seed)
    e = {k: v.copy() for k, v in d.items()}
    m = e["date"] >= cut
    for k in ("toi", "xgf", "gf", "ppd", "ppd_cat", "length"):
        e[k][m] = rng.permutation(e[k][m].ravel()).reshape(e[k][m].shape) * 1.7
    e["home_won"][m] = ~e["home_won"][m]
    e["went_so"][m] = ~e["went_so"][m]
    return e


def goalie_out_games(n=30):
    """The same game every day: 3,600 s, the goalie out for the last 150 (no strength), 5 min
    of power play each way. 3 calls against each team, one of them against a short-handed one."""
    d = {k: v[:n].copy() for k, v in fake_games(3).items()}
    d["season"][:] = 20222023
    d["date"] = np.datetime64("2022-10-01") + np.arange(n)
    d["toi"][:] = 0
    for s, x in (("5v5", 2850.0), ("5v4", 300.0), ("4v5", 300.0)):
        d["toi"][:, :, S_IDX[s]] = x
    d["length"][:] = 3600.0
    d["ppd"][:] = (3, 0, 0)
    d["ppd_cat"][:] = (2, 0, 1)
    return d


def check(name, ok):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    return ok


def main():
    failures = 0
    d = fake_games(1)
    cut = d["date"][d["season"] == 20232024][50]        # mid-season, mid-day block
    e = scramble(d, cut, 2)
    upto = d["date"] <= cut
    print(f"Scrambling every game from {cut} on; checking the {upto.sum()} games up to that date")
    lg_d, lg_e = R.league(d), R.league(e)
    for k in ("rate", "call_rate", "mix", "hxg", "hpp", "e1"):
        failures += not check(f"league {k} unchanged", np.allclose(lg_d[k][upto], lg_e[k][upto]))
    failures += not check("shootout home rate unchanged (earlier seasons only)",
                          np.allclose(lg_d["so"][upto], lg_e["so"][upto], equal_nan=True))
    for H, keep in ((5, 0.5), (40, 1.0)):
        a = R.team_totals(d, lg_d, H, keep)
        b = R.team_totals(e, lg_e, H, keep)
        failures += not check(f"team totals unchanged (H={H}, keep={keep})",
                              np.allclose(a[0][upto], b[0][upto]) and np.allclose(a[1][upto], b[1][upto]))
        ra = R.ratings(*a, lg_d["e1"], 10, 10)
        rb = R.ratings(*b, lg_e["e1"], 10, 10)
        failures += not check(f"ratings unchanged (H={H}, keep={keep})", np.allclose(ra[upto], rb[upto]))
    pa, pb = EL.elo(d, 8, 30, 0.7), EL.elo(e, 8, 30, 0.7)
    failures += not check("Elo chances unchanged", np.allclose(pa[upto], pb[upto]))
    after = d["date"] > cut
    failures += not check("and the scramble does change later games (the test can fail)",
                          not np.allclose(pa[after], pb[after]))
    print("A goalie out for part of regulation (seconds at no strength)")
    g = goalie_out_games()
    lg = R.league(g)
    did, avg = R.contributions(g, lg)
    failures += not check("an average team's expected calls drawn and given up = the league's calls (3 a game)",
                          np.allclose(avg[1:, :, 4:], 3.0) and np.allclose(did[1:, :, 4:], 3.0))
    failures += not check("every second counts once, and the goalie-out ones as even strength",
                          np.allclose(R.strength_secs(g["toi"], g["length"])[0], (3000, 300, 300)))
    failures += not check("the league's even rate divides by them too",
                          np.allclose(lg["call_rate"][1:], (2 / 3000, 0, 1 / 300)))
    print(f"\n{'All passed' if failures == 0 else f'{failures} FAILED'}")
    return failures


if __name__ == "__main__":
    sys.exit(main())
