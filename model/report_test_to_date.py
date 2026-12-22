"""Report-only: every saved model's numbers on the season in progress, as it stands now.

Training-time results (results/<version>/) are frozen at the day each model was made.
This rescores the test season to date with each saved model, on today's table, so the
site's numbers can grow with the season. It trains, picks and saves no model and writes
nothing to the database.

Writes results/test_to_date/:
    summary.csv       one row per model: log loss, AUC, O/E, tip-in O/E, n, dates
    reliability.csv   the live model's ten equal-count groups
    segments.csv      O/E by segment for every model
and site/data/model_checks.json, the live model's segments for the home page's "Where it
still struggles" filters (kinds of shot with SITE_MIN_SHOTS or more), and
site/data/model_report.json, every number and sentence about the season on the model tab
and How it works (worded by export/model_page.py).

Usage (repo root, with the project venv's python):
    .venv/bin/python3 -m model.report_test_to_date
"""
from __future__ import annotations

import importlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from export import model_page

from model import train_v1 as v1
from model import train_v1_fenwick as v1f
from model import train_v1_2_fenwick as v12
from model import train_v1_3_fenwick as v13
from model import train_v1_4_fenwick as v14
from model.reporting import RESULTS_DIR, reliability_table
from model.score_fenwick import DEFAULT_VERSION, MODELS

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
OUT = RESULTS_DIR / "test_to_date"
VERSIONS = ["v1.4.1-fenwick", "v1.4-fenwick", "v1.3-fenwick", "v1.2-fenwick"]
TARGET = v14.TARGET
SITE_JSON = RESULTS_DIR.parent / "site" / "data" / "model_checks.json"
SITE_DIMENSIONS = ["distance", "angle", "shot_type", "strength", "last_event"]
SITE_MIN_SHOTS = 500
GAP_SEED = 20262027        # fixed, so the same games always give the same ranges


def loss_gaps(y, preds, game_ids, n_boot=1000):
    """Log loss of each newer model minus the older one, with 95% ranges from game resamples."""
    _, g = np.unique(game_ids, return_inverse=True)
    G = g.max() + 1
    n = np.bincount(g, minlength=G)
    draws = np.random.default_rng(GAP_SEED).multinomial(G, np.full(G, 1 / G), size=n_boot)
    loss = {v: -np.where(y == 1, np.log(p), np.log1p(-p)) for v, p in preds.items()}
    names = {short: full for full, short in model_page.SHORT.items()}
    out = {}
    for new, old in model_page.PAIRS:
        d = np.bincount(g, loss[names[new]] - loss[names[old]], G)
        lo, hi = np.percentile(draws @ d / (draws @ n), [2.5, 97.5])
        out[(new, old)] = (float(d.sum() / n.sum()), float(lo), float(hi))
    return out


def write_site_json(segs: pd.DataFrame, first, last) -> None:
    live = segs[segs.model == DEFAULT_VERSION]
    old = segs[segs.model == "v1.2-fenwick"].set_index(["dimension", "segment"])["o_e"]
    views = {}
    for dim in SITE_DIMENSIONS:
        d = live[(live.dimension == dim) & (live.n >= SITE_MIN_SHOTS)]
        views[dim] = [{"key": str(r.segment), "shots": int(r.n), "goals": int(r.observed),
                       "xg": round(float(r.predicted), 1),
                       "v12": round(100 * float(old[(dim, r.segment)]))}
                      for r in d.itertuples()]
    SITE_JSON.write_text(json.dumps({"model": DEFAULT_VERSION, "first": str(first),
                                     "last": str(last), "min_shots": SITE_MIN_SHOTS,
                                     "views": views}, indent=1) + "\n")


def main() -> None:
    base = None
    preds = {}
    for version in VERSIONS:
        stem, module = MODELS[version]
        trainer = importlib.import_module(module)
        df = trainer.load_features()
        if version == DEFAULT_VERSION:
            totals = (len(df), df["game_id"].nunique(), df["game_date"].min().date(),
                      df["game_date"].max().date())
        df = df[df["season"] == v13.TEST_SEASON]
        model = joblib.load(v1.ARTIFACT_DIR / f"{stem}.pkl")
        p = pd.Series(model.predict_proba(df[trainer.ALL_FEATURES])[:, 1],
                      index=df["shot_id"].to_numpy())
        if base is None:
            base = df.reset_index(drop=True)
        preds[version] = p.reindex(base["shot_id"]).to_numpy()
        if pd.isna(preds[version]).any():
            raise RuntimeError(f"{version} is missing some test shots.")

    y = base[TARGET].to_numpy()
    first, last = base["game_date"].min().date(), base["game_date"].max().date()
    rows, frames = [], []
    for version, p in preds.items():
        m = v14.summary(y, p, base)
        rows.append({"model": version, "first_game": first, "last_game": last,
                     "games": base["game_id"].nunique(), "goals": int(y.sum()),
                     "xg": float(p.sum()), **m})
        for dim, fn in v12.SEGMENTS.items():
            seg = v1f.segment_calibration(base[TARGET], p, fn(base))
            frames.append(seg.assign(dimension=dim, model=version))
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    rel = reliability_table(base[TARGET], preds[DEFAULT_VERSION])
    rel.to_csv(OUT / "reliability.csv", index=False)
    segs = pd.concat(frames, ignore_index=True)
    segs.to_csv(OUT / "segments.csv", index=False)
    write_site_json(segs, first, last)
    gaps = loss_gaps(y.astype(int), preds, base["game_id"].to_numpy())
    live = segs[segs.model == DEFAULT_VERSION].set_index("segment")
    model_page.write(
        season=f"{str(v13.TEST_SEASON)[:4]}-{str(v13.TEST_SEASON)[6:]}",
        games=int(summary.games[0]), goals=int(y.sum()), first=str(first), last=str(last),
        totals=dict(zip(("shots", "games", "first", "last"), (*totals[:2], *map(str, totals[2:])))),
        models={model_page.SHORT[r.model]: {"n": int(r.n), "xg": r.xg, "log_loss": r.log_loss, "auc": r.auc,
                                            "o_e": r.o_e, "tipin_o_e": r.tipin_o_e} for r in summary.itertuples()},
        gaps=gaps, groups=[(r.mean_pred, r.actual_rate, int(r.n)) for r in rel.itertuples()],
        segments={k: {"shots": int(live.n[k]), "goals": int(live.observed[k]), "xg": float(live.predicted[k])}
                  for k in ("40-60 ft", "60+ ft", "tip-in")})

    print(f"{v13.TEST_SEASON} to date: {first} to {last}, {summary.games[0]} games, "
          f"{len(base):,} attempts, {int(y.sum()):,} goals. Live model: {DEFAULT_VERSION}.")
    print(f"Whole table: {totals[0]:,} attempts in {totals[1]:,} games, {totals[2]} to {totals[3]}.")
    print(summary[["model", "xg", "log_loss", "auc", "o_e", "cal_slope", "tipin_o_e"]]
          .to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\nLog loss gaps, newer minus older (95% from 1,000 game resamples; negative = newer better):")
    for (new, old), (gap, lo, hi) in gaps.items():
        print(f"  {new} - {old}: {gap:+.5f} ({lo:+.5f} to {hi:+.5f})")
    print("\nReliability, live model:")
    print(rel.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    worst = rel.loc[rel["pred_vs_actual_gap"].abs().idxmax()]
    print(f"Biggest gap: group {int(worst['bin'])}, {worst['mean_pred'] * 100:.2f}% predicted, "
          f"{worst['actual_rate'] * 100:.2f}% went in, "
          f"{abs(worst['pred_vs_actual_gap']) * 100:.2f} points.")
    wide = segs.pivot_table(index=["dimension", "segment"], columns="model", values="o_e")
    wide.insert(0, "n", segs[segs.model == DEFAULT_VERSION].set_index(["dimension", "segment"])["n"])
    print("\nO/E by segment:")
    print(wide[["n"] + VERSIONS].to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nWrote {OUT}/")


if __name__ == "__main__":
    main()
