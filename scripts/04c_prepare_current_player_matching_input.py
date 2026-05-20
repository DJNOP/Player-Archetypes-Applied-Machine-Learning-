import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, EXTERNAL_DATA_DIR  # noqa: E402
from src.player_matching import current_player_template_columns, write_current_player_input_template  # noqa: E402


CURRENT_PLAYER_DIR = EXTERNAL_DATA_DIR / "current_players"
TEMPLATE_PATH = CURRENT_PLAYER_DIR / "current_player_input_template.csv"
GUIDE_PATH = DOCS_DIR / "CURRENT_PLAYER_MATCHING_GUIDE.md"


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    template = write_current_player_input_template(TEMPLATE_PATH)
    write_guide(GUIDE_PATH)
    print("Current-player matching input template prepared.\n")
    print(f"Template: {TEMPLATE_PATH}")
    print(f"Columns: {len(template.columns)}")
    print(f"Guide: {GUIDE_PATH}")


def write_guide(path: Path) -> None:
    columns = current_player_template_columns()
    feature_columns = columns[10:]
    guide = f"""# Current Player Matching Guide

## Purpose

Phase 4.1 selects an available-data candidate squad from historical Wyscout open data. It does not claim to be a current world dream team.

To match truly current players, add a documented current player-feature dataset using:

`data/external/current_players/current_player_input_template.csv`

## Required Identity Columns

- `player`
- `team`
- `league`
- `season`
- `position`
- `age`
- `height`
- `weight`
- `foot`
- `minutes`

## Expected Feature Columns

The current-player dataset should include as many of these Wyscout-style features as possible:

{format_column_list(feature_columns)}

## Data Rules

- The input source must be documented before outputs are described as current-player matching.
- The current project data is historical Wyscout public data.
- FBref 2024-25 can be used as recent validation or candidate data, but it should not be called current unless the source date and coverage are documented.
- Do not claim a "current dream team" unless the player-feature dataset is current and documented.
- Do not use betting odds or gambling data.
"""
    path.write_text(guide, encoding="utf-8")


def format_column_list(columns: list[str]) -> str:
    return "\n".join(f"- `{column}`" for column in columns)


if __name__ == "__main__":
    main()
