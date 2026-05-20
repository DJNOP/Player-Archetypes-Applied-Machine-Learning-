import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, EXTERNAL_DATA_DIR  # noqa: E402


COACH_TEMPLATE_COLUMNS = [
    "coach",
    "team",
    "season",
    "preferred_formation",
    "pressing_intensity_low_medium_high",
    "possession_style_low_medium_high",
    "build_up_style_short_mixed_direct",
    "defensive_line_low_medium_high",
    "width_narrow_balanced_wide",
    "notes",
    "source",
]


TEMPLATE_PATH = EXTERNAL_DATA_DIR / "coaches" / "coach_tactical_profiles_template.csv"
REPORT_PATH = DOCS_DIR / "COACH_TACTICAL_PROFILE_PLAN.md"


def write_coach_template(path: Path = TEMPLATE_PATH) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    template = pd.DataFrame(columns=COACH_TEMPLATE_COLUMNS)
    template.to_csv(path, index=False)
    return template


def write_coach_plan(path: Path = REPORT_PATH, template_path: Path = TEMPLATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# Coach Tactical Profile Plan

Coach and tactical-profile data is not currently modelled in this project. This file is a placeholder for a future sourced-data extension only.

Template file:

`{template_path}`

## Required Sourcing Standard

- Every coach/tactical row needs a reliable source.
- Formation and style labels should come from documented match data, trusted tactical reports, or a clearly defined manual coding process.
- Unsourced subjective coach labels should not be used for modelling or player recommendations.

## Planned Fields

The template captures coach, team, season, preferred formation, pressing intensity, possession style, build-up style, defensive line, width, notes, and source.

## Current Use

None. Phase 4.4 creates the template so later work can add sourced coach context. It is not used in goalkeeper clustering, tactical formation fit, team-success modelling, or current/recent-player matching.

## Limitations

Coach fit is easy to overstate without data. Until sourced profiles exist, this project can only discuss archetype and formation-role fit, not whether a player objectively fits a specific coach.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    write_coach_template(TEMPLATE_PATH)
    write_coach_plan(REPORT_PATH, TEMPLATE_PATH)
    print("Coach tactical profile template created.")
    print(f"Template: {TEMPLATE_PATH}")
    print("Coach/tactical data is not modelled until reliable sourced labels are provided.")


if __name__ == "__main__":
    main()
