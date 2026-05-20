import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, TABLES_DIR, WYSCOUT_EXTERNAL_DIR  # noqa: E402
from src.wyscout_features import inspect_event_schema  # noqa: E402
from src.wyscout_loader import (  # noqa: E402
    choose_default_competition,
    list_available_competitions,
    load_events,
    load_matches,
    load_player_metadata,
    load_teams,
    normalize_competition_name,
)


METADATA_COLUMNS = [
    "height",
    "weight",
    "foot",
    "birthDate",
    "role_name",
    "birthArea_name",
    "passportArea_name",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit local public Wyscout data files.")
    parser.add_argument("--root", type=Path, default=WYSCOUT_EXTERNAL_DIR)
    parser.add_argument(
        "--competition",
        default=None,
        help="Competition to audit, e.g. England or World_Cup. Defaults to England if available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    competitions = list_available_competitions(args.root)
    competition = (
        normalize_competition_name(args.competition)
        if args.competition
        else choose_default_competition(args.root)
    )
    if competition not in competitions:
        raise ValueError(
            f"Competition '{competition}' is not available. Available: {competitions}"
        )

    players = load_player_metadata(args.root)
    teams = load_teams(args.root)
    matches = load_matches(competition, args.root)
    events = load_events(competition, args.root)
    schema = inspect_event_schema(events)

    event_types = build_event_types_table(events)
    event_types_path = TABLES_DIR / "wyscout_event_types.csv"
    event_types.to_csv(event_types_path, index=False)

    metadata_audit = build_player_metadata_audit(players)
    metadata_audit_path = TABLES_DIR / "wyscout_player_metadata_audit.csv"
    metadata_audit.to_csv(metadata_audit_path, index=False)

    doc_path = DOCS_DIR / "WYSCOUT_DATA_AUDIT.md"
    doc_path.write_text(
        render_markdown(
            competition=competition,
            competitions=competitions,
            players=players,
            teams=teams,
            matches=matches,
            events=events,
            schema=schema,
            metadata_audit=metadata_audit,
            event_types_path=event_types_path,
            metadata_audit_path=metadata_audit_path,
        ),
        encoding="utf-8",
    )

    print("Wyscout data audit complete.\n")
    print(f"Competition audited: {competition}")
    print(f"Available competitions: {competitions}")
    print(f"Players: {len(players)}")
    print(f"Teams: {len(teams)}")
    print(f"Matches: {len(matches)}")
    print(f"Events: {len(events)}")
    print("\nEventName values:")
    for value in schema["event_names"]:
        print(f"- {value}")
    print("\nSubEventName values:")
    for value in schema["sub_event_names"]:
        print(f"- {value}")
    print("\nMetadata audit:")
    print(metadata_audit.to_string(index=False))
    print("\nSaved outputs:")
    print(f"- {event_types_path}")
    print(f"- {metadata_audit_path}")
    print(f"- {doc_path}")


def build_event_types_table(events: pd.DataFrame) -> pd.DataFrame:
    table = (
        events.groupby(["eventName", "subEventName"], dropna=False)
        .size()
        .reset_index(name="event_count")
        .sort_values("event_count", ascending=False)
    )
    return table


def build_player_metadata_audit(players: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in METADATA_COLUMNS:
        present = column in players.columns
        if present:
            non_missing = int(players[column].notna().sum())
            unique_non_missing = int(players[column].nunique(dropna=True))
            missing_pct = round(players[column].isna().mean() * 100, 2)
        else:
            non_missing = 0
            unique_non_missing = 0
            missing_pct = 100.0

        rows.append(
            {
                "metadata_field": column,
                "present": present,
                "non_missing_count": non_missing,
                "missing_pct": missing_pct,
                "unique_non_missing": unique_non_missing,
                "useful": present and non_missing > 0 and unique_non_missing > 0,
            }
        )
    return pd.DataFrame(rows)


def render_markdown(
    competition: str,
    competitions: list[str],
    players: pd.DataFrame,
    teams: pd.DataFrame,
    matches: pd.DataFrame,
    events: pd.DataFrame,
    schema: dict[str, object],
    metadata_audit: pd.DataFrame,
    event_types_path: Path,
    metadata_audit_path: Path,
) -> str:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""# Wyscout Data Audit

Generated: {generated}

## Source

Public Wyscout soccer match event dataset by Pappalardo et al., downloaded from Figshare.

## Available Competitions

{_list_to_markdown(competitions)}

## Audited Competition

- Competition: `{competition}`
- Players: {len(players)}
- Teams: {len(teams)}
- Matches: {len(matches)}
- Events: {len(events)}

## Event Schema

Columns:

```text
{", ".join(schema["columns"])}
```

Event names:

{_list_to_markdown(schema["event_names"])}

Sub-event names:

{_list_to_markdown(schema["sub_event_names"])}

## Player Metadata Audit

{_df_to_markdown_table(metadata_audit)}

## Saved Outputs

- Event type table: `{event_types_path}`
- Player metadata audit: `{metadata_audit_path}`
"""


def _list_to_markdown(values: list[str]) -> str:
    if not values:
        return "- None"
    return "\n".join(f"- {value}" for value in values)


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(str(row[column]) for column in columns) + " |"
        for _, row in df.iterrows()
    ]
    return "\n".join([header, separator] + rows)


if __name__ == "__main__":
    main()

