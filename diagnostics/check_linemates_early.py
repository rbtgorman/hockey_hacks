"""Read-only check: how do regular linemates' lifts look partway through a season?

A pair's own point rates come from the same games being tested, so with few games together
lift is pulled toward 1 (one game together gives exactly 1). This cuts each season off after
its first N games and works out the 55-100% bin again, with check_linemate_points.py's
functions, to see how much of "lower so far" is just the time of year.

Run: .venv/bin/python -m diagnostics.check_linemates_early 2>/dev/null > results/checks/linemates_early.txt
"""
import numpy as np

from diagnostics import check_linemate_points as lm
from ingest.db import pg_conn

CUTS = (30, 100, 200, 330, 584, None)


def main():
    print("Lift for regular linemates (55-100% link), each season cut off after its first N games\n")
    print("  season     games  5-on-5  power play")
    for season in lm.MAIN_SEASONS + [lm.CHECK_SEASON]:
        data = lm.build([season])[0]
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute("""SELECT game_id FROM games WHERE season = %s AND game_type = 2
                           AND game_state = 'OFF' ORDER BY game_date, game_id""", (season,))
            order = [r[0] for r in cur.fetchall()]
        for n in sorted({min(c or len(order), len(order)) for c in CUTS}):
            keep = np.isin(data["game"], order[:n])
            cut = {c: v[keep] for c, v in data.items()}
            lifts = []
            for s in ("5v5", "pp"):
                P = lm.prep(cut, s)
                st = lm.stats(P, np.ones(len(P["a"])), lm.pair_rates(P))["all"]
                lifts.append(lm.summarize(st)["lift"][4])
            print(f"  {season}  {n:>5,d}  {lifts[0]:6.2f}  {lifts[1]:10.2f}")


if __name__ == "__main__":
    main()
