"""The live shot model (v1.4.1-fenwick) in one file: 17 facts about a shot in, the chance
it goes in out.

Being rewritten by hand from model/train_v1_4_1_fenwick.py, which gets the same model
through seven older versions. It's done when tests/test_xg.py passes: every shot has to
get the same xG as the saved model.

    .venv/bin/python -m tests.test_xg      # says which function to write next
    .venv/bin/python -m model.xg           # train and print how it does
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ingest.db import pg_conn

NUMERIC = ["distance_ft", "angle_deg", "x_norm", "y_norm", "score_diff",
           "seconds_since_last_event", "distance_from_last_event_ft", "period_num",
           "seconds_remaining_in_period"]
YES_NO = ["is_rebound", "is_rush", "empty_net", "is_post_rebound", "last_event_by_shooting_team"]
CATEGORIES = ["shot_type", "strength_state", "last_event_type"]
FEATURES = NUMERIC + YES_NO + CATEGORIES      # keep this order: the model depends on it
TARGET = "is_goal"

TRAIN_SEASONS = [20222023, 20232024, 20242025, 20252026]
TEST_SEASON = 20262027

# Picked on the second half of 2025-26 and frozen (results/v1_4-fenwick/selection.json
# and results/v1_5-fenwick/selection.json). Don't tune these.
N_TREES = 1692
SETTINGS = dict(
    objective="binary", metric="binary_logloss", importance_type="gain",
    random_state=42, verbose=-1, n_jobs=-1,
    learning_rate=0.0313799986210969, num_leaves=11, max_depth=-1, min_child_samples=153,
    reg_alpha=2.265506976212656, reg_lambda=0.0159687861464858,
    subsample=0.9378552667752992, subsample_freq=1, colsample_bytree=0.5519592720795523,
    max_bin=511, monotone_constraints_method="intermediate",
)


def load_shots() -> pd.DataFrame:
    """Every unblocked shot, one row each, with its season and game date.

    - From shot_features_fenwick joined to games (on game_id) for season and game_date.
    - ORDER BY game_date, game_id, event_idx. LightGBM samples rows, so order matters.
    - YES_NO and TARGET become 0/1 integers, CATEGORIES become pandas categories, and
      NUMERIC goes through pd.to_numeric (missing stays missing).
    - Turn text into categories on the whole table, before splitting. Why does that matter?
    """
    raise NotImplementedError("load_shots")


def split_by_season(shots: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test): TRAIN_SEASONS to learn from, TEST_SEASON to be graded on.

    Be ready to say why this isn't a random split.
    """
    raise NotImplementedError("split_by_season")


def season_weights(seasons: pd.Series) -> np.ndarray:
    """How much each shot counts: 1 for 2025-26, and half as much for each season before
    (0.5, 0.25, 0.125)."""
    raise NotImplementedError("season_weights")


def train(shots: pd.DataFrame) -> lgb.LGBMClassifier:
    """Fit the model on FEATURES and TARGET.

    - lgb.LGBMClassifier with SETTINGS and n_estimators=N_TREES.
    - monotone_constraints: one number per feature, -1 for distance_ft and 0 for the rest,
      so xG can never go up as a shot moves farther out.
    - .fit() needs categorical_feature=CATEGORIES and sample_weight=season_weights(...).
    """
    raise NotImplementedError("train")


def evaluate(y: np.ndarray, xg: np.ndarray) -> dict:
    """How good the chances are. Keys:

    - "log_loss" and "auc", from sklearn.metrics
    - "goals_vs_xg": goals divided by total xG (1.00 is right on)
    - "biggest_gap": sort the shots by xG, cut them into ten even groups, and take the
      largest difference between average xG and the share that went in
      (pd.qcut with duplicates="drop" does the cutting)
    """
    raise NotImplementedError("evaluate")


def main() -> None:
    shots = load_shots()
    learn, test = split_by_season(shots)
    model = train(learn)
    xg = model.predict_proba(test[FEATURES])[:, 1]
    print(f"Learned from {len(learn):,} shots, graded on {len(test):,} it never saw")
    for name, value in evaluate(test[TARGET].to_numpy(), xg).items():
        print(f"  {name:12} {value:.4f}")


if __name__ == "__main__":
    main()
