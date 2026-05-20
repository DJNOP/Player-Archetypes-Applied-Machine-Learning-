import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, EXTERNAL_DATA_DIR, FBREF_PROCESSED_DATA_DIR, LATEST_REPORTS_DIR, LATEST_TABLES_DIR  # noqa: E402
from src.fbref_current_players import convert_fbref_to_current_player_input, load_fbref_processed  # noqa: E402


FBREF_PATH = FBREF_PROCESSED_DATA_DIR / "player_season_features_fbref_big5.csv"
CURRENT_PLAYER_DIR = EXTERNAL_DATA_DIR / "current_players"
CURRENT_PLAYER_PATH = CURRENT_PLAYER_DIR / "current_player_features.csv"
REPORT_PATH = DOCS_DIR / "FBREF_CURRENT_PLAYER_INPUT_REPORT.md"


def main() -> None:
    CURRENT_PLAYER_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        fbref = load_fbref_processed(FBREF_PATH)
        current_input, mapping, summary = convert_fbref_to_current_player_input(fbref)
    except (FileNotFoundError, ValueError) as exc:
        write_failure_report(str(exc))
        print("FBref current-player input build failed cleanly.\n")
        print(str(exc))
        print(f"Report: {REPORT_PATH}")
        return

    current_input.to_csv(CURRENT_PLAYER_PATH, index=False)
    mapping.to_csv(LATEST_TABLES_DIR / "current_player_fbref_column_mapping.csv", index=False)
    write_report(summary, mapping)
    (LATEST_REPORTS_DIR / REPORT_PATH.name).write_text(REPORT_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    print("FBref current/recent-player input built.\n")
    print(f"Seasons available: {summary['available_seasons']}")
    print(f"Selected season: {summary['selected_season']}")
    print(f"Season status: {summary['season_status']}")
    print(f"Leagues available: {summary['available_leagues']}")
    print(f"Rows selected: {summary['rows_selected']}")
    print(f"Unique players selected: {summary['unique_players_selected']}")
    print(f"Output: {CURRENT_PLAYER_PATH}")
    print(f"Mapping: {LATEST_TABLES_DIR / 'current_player_fbref_column_mapping.csv'}")


def write_failure_report(message: str) -> None:
    report = f"""# FBref Current Player Input Report

## Status

Current/recent-player input was not created.

Reason:

{message}

Expected processed FBref table:

`{FBREF_PATH}`

The builder prefers 2025-26 if present, otherwise 2024-25. If neither season exists, rebuild/update the FBref processed table before Phase 4.3.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def write_report(summary: dict[str, object], mapping) -> None:
    used = mapping[mapping["used_in_current_input_yes_no"] == "yes"]
    missing = mapping[mapping["used_in_current_input_yes_no"] != "yes"]
    status_text = (
        "This dataset is recent rather than truly current."
        if summary["season_status"] == "recent_not_current"
        else "This dataset is the latest available FBref season in the processed table."
    )
    report = f"""# FBref Current Player Input Report

## Source And Season

- Source: existing processed FBref Big 5 player-season table
- Processed input: `{FBREF_PATH}`
- Current-player output: `{CURRENT_PLAYER_PATH}`
- Available seasons: {summary['available_seasons']}
- Selected season: {summary['selected_season']}
- Season status: {summary['season_status']}

{status_text}

## Coverage

- Leagues: {summary['available_leagues']}
- Player rows: {summary['rows_selected']}
- Unique players: {summary['unique_players_selected']}

## Required Metadata

The required columns `player`, `team`, `league`, `season`, `position`, `age`, and `minutes` are filled from FBref where possible.

Missing metadata fields:

- height
- weight
- foot

These are retained as columns but left missing or `unknown`. Values were not invented.

## Feature Mapping

Mapped fields:

{format_mapping(used)}

Missing or unavailable optional fields:

{format_mapping(missing)}

## Matching Limitations

- FBref provides aggregate player-season statistics, while Wyscout archetypes were learned from event-level action profiles.
- Some advanced FBref fields may be sparse or blank in the processed table.
- The selected season should be described as recent unless it is truly the current season for the report date.
- No betting odds or gambling data are used.
- Country/nationality, team success, standings, points, and rank are not used as matching inputs.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def format_mapping(mapping) -> str:
    if mapping.empty:
        return "- None."
    rows = []
    for _, row in mapping.iterrows():
        source = row["fbref_column"] if row["fbref_column"] else "not available"
        rows.append(f"- `{row['current_player_column']}` <- `{source}`: {row['reason']}")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
