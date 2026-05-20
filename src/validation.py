from pathlib import Path

import numpy as np
import pandas as pd

from src.features import ACTION_COLUMNS, PER90_COLUMNS


REQUIRED_PLAYER_FEATURE_COLUMNS = [
    "player_id",
    "player_name",
    "team",
    "country",
    "height",
    "weight",
    "birth_date",
    "main_position",
    "matches_played",
    "starts",
    "minutes",
] + ACTION_COLUMNS + PER90_COLUMNS


def validate_player_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Expected player feature file does not exist: {path}")

    player_features = pd.read_csv(path)
    if player_features.empty:
        raise ValueError(f"Player feature file has no rows: {path}")

    missing = [
        column
        for column in REQUIRED_PLAYER_FEATURE_COLUMNS
        if column not in player_features.columns
    ]
    if missing:
        raise ValueError(f"Player feature file is missing required columns: {missing}")

    per90_values = player_features[PER90_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(per90_values).all():
        raise ValueError("Per-90 columns contain non-finite values.")

    return player_features

