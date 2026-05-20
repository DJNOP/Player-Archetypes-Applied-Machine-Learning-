import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LATEST_TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.team_success import (  # noqa: E402
    build_team_success_by_competition,
    build_team_success_summary,
    build_wyscout_team_success_table,
)


OUTPUT_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_success_wyscout.csv"


def main() -> None:
    WYSCOUT_PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    team_success = build_wyscout_team_success_table()
    team_success.to_csv(OUTPUT_PATH, index=False)
    build_team_success_summary(team_success).to_csv(
        LATEST_TABLES_DIR / "team_success_summary.csv", index=False
    )
    build_team_success_by_competition(team_success).to_csv(
        LATEST_TABLES_DIR / "team_success_by_competition.csv", index=False
    )

    domestic = team_success[team_success["tournament_mode"] == False]  # noqa: E712
    print("Wyscout team success table complete.\n")
    print(f"Rows: {len(team_success)}")
    print(f"Domestic modelling rows: {len(domestic)}")
    print(f"Competitions: {', '.join(sorted(team_success['competition'].unique()))}")
    print(f"Domestic competitions: {', '.join(sorted(domestic['competition'].unique()))}")
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Latest tables: {LATEST_TABLES_DIR}")


if __name__ == "__main__":
    main()
