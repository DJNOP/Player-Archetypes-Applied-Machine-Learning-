from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.latest_outputs import (  # noqa: E402
    LATEST_REPORTS_DIR,
    LATEST_TABLES_DIR,
    append_latest_manifest,
    ensure_latest_dirs,
    manifest_row,
)


DOC_OUT = PROJECT_ROOT / "docs" / "deliverables" / "DATA_USAGE_EXPLANATION.md"
REPORT_OUT = LATEST_REPORTS_DIR / "DATA_USAGE_EXPLANATION.md"
TABLE_OUT = LATEST_TABLES_DIR / "data_unit_explanation.csv"


def build_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "data_unit": "raw event row",
                "meaning": "One football action from Wyscout event data.",
                "example": "A pass, shot, duel, tackle, interception, clearance, cross, or recovery.",
                "used_for": "Feature engineering input.",
                "important_note": "The main ML models do not cluster raw event rows directly.",
            },
            {
                "data_unit": "player-match row",
                "meaning": "A temporary aggregation of one player in one match.",
                "example": "Messi's actions in one Barcelona match.",
                "used_for": "Intermediate aggregation and quality checks.",
                "important_note": "This is not the final clustering unit.",
            },
            {
                "data_unit": "player-team-competition/season snapshot",
                "meaning": "Events aggregated for one player in one team and competition/season context.",
                "example": "Messi (Barcelona, 2017/18); Ronaldo (Real Madrid, 2017/18).",
                "used_for": "Main outfield clustering unit.",
                "important_note": "Players are snapshots, not permanent career identities.",
            },
            {
                "data_unit": "frozen archetype label",
                "meaning": "Human-readable interpretation of one frozen Wyscout outfield cluster.",
                "example": "Creative inside forward; Defensive possession midfielder.",
                "used_for": "Player interpretation and team-composition aggregation.",
                "important_note": "Labels interpret unsupervised clusters; they are not official positions.",
            },
            {
                "data_unit": "team-competition/season row",
                "meaning": "A team's archetype composition and success metrics in one competition/season.",
                "example": "Manchester City (Premier League 2017/18).",
                "used_for": "Team-success modelling.",
                "important_note": "Team rows are season/competition snapshots.",
            },
            {
                "data_unit": "team-success target",
                "meaning": "Outcome-style team metric used for association modelling.",
                "example": "Points per match; rank percentile.",
                "used_for": "Regression target and robustness checks.",
                "important_note": "This is association analysis, not causal proof or forecasting guarantee.",
            },
        ]
    )


def build_markdown(table: pd.DataFrame) -> str:
    return f"""# Data Usage Explanation

The project starts from Wyscout open event data. The raw data is event-based:
each row is an action such as a pass, shot, duel, carry-like action, tackle,
interception, clearance, cross, recovery, foul, or similar football event.

The main machine-learning input is not the raw event table directly. Events are
aggregated into tabular player snapshots, then those player snapshots are
clustered into archetypes. A player snapshot means one player in one
team-competition/season context, for example:

- Lionel Messi (Barcelona, 2017/18)
- Cristiano Ronaldo (Real Madrid, 2017/18)

This matters because players are not treated as permanent career identities.
The same player can have different snapshots across teams, seasons, and
competitions.

For the team model, the unit changes again. Player archetype minutes are
aggregated into team-competition/season rows, for example:

- Manchester City (Premier League 2017/18)
- Atlético Madrid (La Liga 2017/18)

The team-success model is tabular after event aggregation. It uses team
composition features, such as the share of minutes played by different
archetype groups, to model points per match and related success metrics. These
relationships are predictive associations, not causal proof.

## Data Units

{table.to_markdown(index=False)}

## Source Roles

- Wyscout is the main event-level source and defines the frozen 18 outfield
  archetypes.
- Goalkeepers are handled separately because their event profile and missing
  shot-stopping data make them different from outfield players.
- StatsBomb is external event-data validation, not a replacement training set.
- FBref is aggregate/recent-player support.
- Action-value/xT is an appendix extension for richer interpretation.
"""


def main() -> None:
    ensure_latest_dirs()
    DOC_OUT.parent.mkdir(parents=True, exist_ok=True)
    table = build_table()
    table.to_csv(TABLE_OUT, index=False)
    markdown = build_markdown(table)
    DOC_OUT.write_text(markdown, encoding="utf-8")
    REPORT_OUT.write_text(markdown, encoding="utf-8")
    append_latest_manifest(
        [
            manifest_row(DOC_OUT, REPORT_OUT, "md", "method_explanation", "Plain-language explanation of data units.", "No model outputs changed."),
            manifest_row(TABLE_OUT, TABLE_OUT, "csv", "method_table", "Data unit explanation table.", "Rows describe project data units."),
        ]
    )
    print("Data usage explanation created.")


if __name__ == "__main__":
    main()

