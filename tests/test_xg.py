"""Does model/xg.py give the live model? Stops at the first function that isn't right yet.

Needs the database and the saved v1.4.1 model, so it runs on the PC only, not in CI.

    .venv/bin/python -m tests.test_xg
"""
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from model import xg
from model.reporting import max_abs_gap, reliability_table
from sklearn.metrics import log_loss, roc_auc_score

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
SAVED = "model/artifacts/xg_v1_4_1_fenwick.pkl"


def step(name, fn):
    try:
        out = fn()
    except NotImplementedError:
        print(f"NEXT  {name}: not written yet")
        sys.exit(1)
    except AssertionError as e:
        print(f"FAIL  {name}: {e}")
        sys.exit(1)
    print(f"ok    {name}")
    return out


def check_load():
    d = xg.load_shots()
    missing = [c for c in xg.FEATURES + [xg.TARGET, "season", "game_date", "game_id"]
               if c not in d.columns]
    assert not missing, f"missing columns {missing}"
    assert len(d) > 520_000, f"only {len(d):,} shots; there should be more than 520,000"
    order = d[["game_date", "game_id", "event_idx"]].reset_index(drop=True)
    assert order.equals(order.sort_values(list(order)).reset_index(drop=True)), \
        "rows aren't in game_date, game_id, event_idx order"
    for c in xg.YES_NO + [xg.TARGET]:
        assert pd.api.types.is_integer_dtype(d[c]), f"{c} should be 0/1 integers"
    for c in xg.CATEGORIES:
        assert isinstance(d[c].dtype, pd.CategoricalDtype), f"{c} should be a category"
    for c in xg.NUMERIC:
        assert pd.api.types.is_numeric_dtype(d[c]), f"{c} should be a number"
    return d


def check_split(d):
    learn, test = xg.split_by_season(d)
    assert sorted(learn.season.unique()) == xg.TRAIN_SEASONS, "wrong seasons to learn from"
    assert list(test.season.unique()) == [xg.TEST_SEASON], "wrong season to test on"
    assert len(learn) + len(test) == len(d), "some shots are in neither part"
    return learn, test


def check_weights():
    w = np.asarray(xg.season_weights(pd.Series([20252026, 20222023, 20242025, 20232024])))
    assert np.allclose(w, [1, .125, .5, .25]), f"got {w}, wanted [1, 0.125, 0.5, 0.25]"


def check_model(learn, d):
    model = xg.train(learn)
    mine = model.predict_proba(d[xg.FEATURES])[:, 1]
    live = joblib.load(SAVED).predict_proba(d[xg.FEATURES])[:, 1]
    gap = np.abs(mine - live)
    assert gap.max() < 1e-6, (f"{(gap >= 1e-6).sum():,} shots get a different xG than the "
                              f"live model (biggest difference {gap.max():.4f})")
    return mine


def check_evaluate(test, p):
    y = test[xg.TARGET].to_numpy()
    got = xg.evaluate(y, p)
    want = {"log_loss": log_loss(y, p), "auc": roc_auc_score(y, p),
            "goals_vs_xg": y.sum() / p.sum(), "biggest_gap": max_abs_gap(reliability_table(y, p))}
    for k, v in want.items():
        assert k in got, f"no '{k}' in the result"
        assert abs(got[k] - v) < 1e-6, f"{k} is {got[k]:.6f}, should be {v:.6f}"


def main():
    d = step("load_shots", check_load)
    learn, test = step("split_by_season", lambda: check_split(d))
    step("season_weights", check_weights)
    p = step("train (takes a bit)", lambda: check_model(learn, d))
    step("evaluate", lambda: check_evaluate(test, p[(d.season == xg.TEST_SEASON).to_numpy()]))
    print("\nEvery shot gets the same xG as the live model. model/xg.py is done.")


if __name__ == "__main__":
    main()
