import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LATEST_TABLES_DIR, PROCESSED_DATA_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.goalkeeper_features import (  # noqa: E402
    build_goalkeeper_feature_summary,
    build_goalkeeper_features_from_wyscout,
    build_goalkeeper_missingness,
    load_wyscout_goalkeeper_source,
)


WYSCOUT_SOURCE_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_features_wyscout_all_competitions.csv"
GOALKEEPER_PROCESSED_DIR = PROCESSED_DATA_DIR / "goalkeepers"
GOALKEEPER_FEATURES_PATH = GOALKEEPER_PROCESSED_DIR / "goalkeeper_features.csv"


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    GOALKEEPER_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    source = load_wyscout_goalkeeper_source(WYSCOUT_SOURCE_PATH)
    goalkeepers, availability = build_goalkeeper_features_from_wyscout(source)
    summary = build_goalkeeper_feature_summary(goalkeepers)
    missingness = build_goalkeeper_missingness(goalkeepers)

    goalkeepers.to_csv(GOALKEEPER_FEATURES_PATH, index=False)
    availability.to_csv(LATEST_TABLES_DIR / "goalkeeper_feature_availability.csv", index=False)
    summary.to_csv(LATEST_TABLES_DIR / "goalkeeper_feature_summary.csv", index=False)
    missingness.to_csv(LATEST_TABLES_DIR / "goalkeeper_missingness.csv", index=False)

    print("Goalkeeper feature table built.\n")
    print("Source: Wyscout public all-competition player features")
    print(f"Goalkeeper rows: {len(goalkeepers)}")
    print(f"Unique goalkeepers: {goalkeepers['player_id'].nunique()}")
    print(f"Output: {GOALKEEPER_FEATURES_PATH}")
    print(f"Availability: {LATEST_TABLES_DIR / 'goalkeeper_feature_availability.csv'}")


if __name__ == "__main__":
    main()
