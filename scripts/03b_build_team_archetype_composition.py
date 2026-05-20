import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LATEST_TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.team_composition import (  # noqa: E402
    build_feature_column_table,
    build_team_archetype_composition,
    build_team_composition_summary,
    select_model_feature_columns,
    validate_domestic_success_matches,
)


LABELED_ARCHETYPES_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_labeled_wyscout.csv"
TEAM_SUCCESS_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_success_wyscout.csv"
OUTPUT_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_archetype_composition_wyscout.csv"


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    WYSCOUT_PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not LABELED_ARCHETYPES_PATH.exists():
        raise FileNotFoundError(
            f"Missing labelled Wyscout archetypes: {LABELED_ARCHETYPES_PATH}. "
            "Run python scripts/02e_freeze_manual_archetype_labels.py first."
        )
    if not TEAM_SUCCESS_PATH.exists():
        raise FileNotFoundError(
            f"Missing team success table: {TEAM_SUCCESS_PATH}. "
            "Run python scripts/03a_build_wyscout_team_success_table.py first."
        )

    players = pd.read_csv(LABELED_ARCHETYPES_PATH)
    team_success = pd.read_csv(TEAM_SUCCESS_PATH)
    composition = build_team_archetype_composition(players, team_success)
    validate_domestic_success_matches(composition)

    feature_columns = select_model_feature_columns(composition)
    composition.to_csv(OUTPUT_PATH, index=False)
    build_team_composition_summary(composition, feature_columns).to_csv(
        LATEST_TABLES_DIR / "team_archetype_composition_summary.csv", index=False
    )
    build_feature_column_table(composition, feature_columns).to_csv(
        LATEST_TABLES_DIR / "team_archetype_feature_columns.csv", index=False
    )

    domestic = composition[composition["tournament_mode"] == False]  # noqa: E712
    print("Team archetype-composition table complete.\n")
    print(f"Rows: {len(composition)}")
    print(f"Domestic modelling rows: {len(domestic)}")
    print(f"Candidate model features: {len(feature_columns)}")
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Latest tables: {LATEST_TABLES_DIR}")


if __name__ == "__main__":
    main()
