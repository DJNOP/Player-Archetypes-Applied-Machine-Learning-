import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, EXTERNAL_DATA_DIR, LATEST_TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.current_player_matching import (  # noqa: E402
    build_current_player_feature_mapping,
    validate_current_player_input_file,
    write_missing_current_data_doc,
)
from src.player_matching import current_player_template_columns  # noqa: E402


CURRENT_INPUT_PATH = EXTERNAL_DATA_DIR / "current_players" / "current_player_features.csv"
WYSCOUT_PLAYERS_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_labeled_wyscout.csv"
MISSING_DOC_PATH = DOCS_DIR / "CURRENT_PLAYER_DATA_MISSING.md"


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    result, validation, data = validate_current_player_input_file(CURRENT_INPUT_PATH)
    validation.to_csv(LATEST_TABLES_DIR / "current_player_input_validation.csv", index=False)

    if data is None:
        template_data = pd.DataFrame(columns=current_player_template_columns())
        mapping = build_current_player_feature_mapping(template_data, prototype_features=prototype_features())
        mapping.to_csv(LATEST_TABLES_DIR / "current_player_feature_mapping.csv", index=False)
        write_missing_current_data_doc(MISSING_DOC_PATH, CURRENT_INPUT_PATH)
        print("Current-player data is missing; Phase 4.2 validation exited cleanly.\n")
        print(f"Expected file: {CURRENT_INPUT_PATH}")
        print(f"Required columns are documented in: {MISSING_DOC_PATH}")
        print(f"Validation table: {LATEST_TABLES_DIR / 'current_player_input_validation.csv'}")
        return

    mapping = build_current_player_feature_mapping(data, prototype_features=prototype_features())
    mapping.to_csv(LATEST_TABLES_DIR / "current_player_feature_mapping.csv", index=False)

    if not result.valid:
        print("Current-player data was found but did not pass validation; no matching should be run yet.\n")
        print(result.message)
        print(f"Validation table: {LATEST_TABLES_DIR / 'current_player_input_validation.csv'}")
        return

    print("Current-player input validation complete.\n")
    print(f"Rows: {result.rows}")
    print(f"Current source documented: {'yes' if result.current_documented else 'no'}")
    print(f"Validation table: {LATEST_TABLES_DIR / 'current_player_input_validation.csv'}")
    print(f"Feature mapping: {LATEST_TABLES_DIR / 'current_player_feature_mapping.csv'}")


def prototype_features() -> list[str]:
    if not WYSCOUT_PLAYERS_PATH.exists():
        return []
    players = pd.read_csv(WYSCOUT_PLAYERS_PATH, nrows=5)
    return [column for column in players.columns if column.endswith("_per90") or column.endswith("_rate") or column.endswith("_p90") or column in {"crossing_intensity", "total_actions_per90", "shooting_intensity"}]


if __name__ == "__main__":
    main()
