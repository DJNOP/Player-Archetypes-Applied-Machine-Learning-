import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DOCS_DIR,
    PLAYER_FEATURES_PATH,
    PLAYER_MATCH_FEATURES_PATH,
    RAW_DATA_DIR,
    TABLES_DIR,
    WYSCOUT_PLAYERS_PATH,
)
from src.metadata_sources import (  # noqa: E402
    CANDIDATE_MATCH_COLUMNS,
    create_name_match_candidates,
    load_wyscout_player_metadata,
)


METADATA_FIELDS = {
    "height": ["height"],
    "weight": ["weight"],
    "birth_date": ["birth_date"],
    "foot": ["foot", "preferred_foot"],
    "country": ["country", "nationality"],
    "position": ["main_position", "position"],
}

RAW_SEARCH_TERMS = [
    "height",
    "weight",
    "birth_date",
    "birth",
    "foot",
    "preferred_foot",
    "country",
    "nationality",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Phase 1 data outputs and available player metadata."
    )
    parser.add_argument("--player-features", type=Path, default=PLAYER_FEATURES_PATH)
    parser.add_argument(
        "--player-match-features", type=Path, default=PLAYER_MATCH_FEATURES_PATH
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--docs-dir", type=Path, default=DOCS_DIR)
    parser.add_argument("--wyscout-players", type=Path, default=WYSCOUT_PLAYERS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.docs_dir.mkdir(parents=True, exist_ok=True)

    player_features = _read_required_csv(args.player_features, "player_features")
    player_match_features = _read_required_csv(
        args.player_match_features, "player_match_features"
    )

    missingness = build_missingness_table(player_features)
    missingness_path = args.tables_dir / "player_features_missingness.csv"
    missingness.to_csv(missingness_path, index=False)

    metadata_audit = build_metadata_audit(player_features)
    metadata_audit_path = args.tables_dir / "player_metadata_audit.csv"
    metadata_audit.to_csv(metadata_audit_path, index=False)

    raw_field_audit = inspect_statsbomb_raw_fields(args.raw_dir)
    wyscout_metadata, wyscout_status = try_load_wyscout(args.wyscout_players)
    candidate_matches = build_candidate_matches(player_features, wyscout_metadata)
    candidate_path = args.tables_dir / "statsbomb_wyscout_name_match_candidates.csv"
    candidate_matches.to_csv(candidate_path, index=False)

    summary = build_summary(player_features, player_match_features)
    data_audit_path = args.docs_dir / "DATA_AUDIT.md"
    data_audit_path.write_text(
        render_data_audit_markdown(
            summary=summary,
            player_features=player_features,
            player_match_features=player_match_features,
            missingness=missingness,
            metadata_audit=metadata_audit,
            raw_field_audit=raw_field_audit,
            wyscout_status=wyscout_status,
            candidate_matches=candidate_matches,
            output_paths={
                "missingness": missingness_path,
                "metadata_audit": metadata_audit_path,
                "candidate_matches": candidate_path,
            },
        ),
        encoding="utf-8",
    )

    print_audit_summary(
        summary=summary,
        player_features=player_features,
        player_match_features=player_match_features,
        metadata_audit=metadata_audit,
        raw_field_audit=raw_field_audit,
        wyscout_status=wyscout_status,
        output_paths={
            "missingness": missingness_path,
            "metadata_audit": metadata_audit_path,
            "candidate_matches": candidate_path,
            "data_audit": data_audit_path,
        },
    )


def _read_required_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required {name} file not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Required {name} file is empty: {path}")
    return df


def build_missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in df.columns:
        missing_count = int(df[column].isna().sum())
        rows.append(
            {
                "column": column,
                "dtype": str(df[column].dtype),
                "row_count": len(df),
                "missing_count": missing_count,
                "non_missing_count": int(len(df) - missing_count),
                "missing_pct": round(missing_count / len(df) * 100, 2),
                "unique_non_missing": int(df[column].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_pct", "column"], ascending=[False, True])


def build_metadata_audit(player_features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field, candidate_columns in METADATA_FIELDS.items():
        source_column = next(
            (column for column in candidate_columns if column in player_features.columns),
            None,
        )
        if source_column is None:
            rows.append(
                {
                    "metadata_field": field,
                    "source_column": pd.NA,
                    "present": False,
                    "non_missing_count": 0,
                    "missing_pct": 100.0,
                    "unique_non_missing": 0,
                    "useful": False,
                    "note": "No matching column in player_features.csv.",
                }
            )
            continue

        series = player_features[source_column]
        non_missing_count = int(series.notna().sum())
        unique_non_missing = int(series.nunique(dropna=True))
        useful = non_missing_count > 0 and unique_non_missing > 0
        rows.append(
            {
                "metadata_field": field,
                "source_column": source_column,
                "present": True,
                "non_missing_count": non_missing_count,
                "missing_pct": round(series.isna().mean() * 100, 2),
                "unique_non_missing": unique_non_missing,
                "useful": useful,
                "note": "Usable values found." if useful else "Column exists but all values are missing.",
            }
        )

    return pd.DataFrame(rows)


def inspect_statsbomb_raw_fields(raw_dir: Path) -> pd.DataFrame:
    records = []
    files = list(_iter_raw_json_files(raw_dir))

    for path in files:
        try:
            with path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except json.JSONDecodeError as exc:
            records.append(
                {
                    "source": _source_from_path(path),
                    "file": str(path),
                    "matched_term": "read_error",
                    "field_path": "json",
                    "field_name": "json",
                    "sample_value": f"Could not parse JSON: {exc}",
                    "metadata_use": "not usable",
                }
            )
            continue

        found = _search_nested_keys(payload)
        for item in found:
            records.append(
                {
                    "source": _source_from_path(path),
                    "file": str(path),
                    **item,
                    "metadata_use": _metadata_use(item["field_name"], item["field_path"]),
                }
            )

    if not records:
        return pd.DataFrame(
            columns=[
                "source",
                "file",
                "matched_term",
                "field_path",
                "field_name",
                "sample_value",
                "metadata_use",
            ]
        )

    audit = pd.DataFrame(records)
    return audit.drop_duplicates(["source", "field_path", "field_name"]).sort_values(
        ["source", "field_path"]
    )


def _iter_raw_json_files(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        return []

    lineups = sorted((raw_dir / "lineups").glob("*.json"))
    events = sorted((raw_dir / "events").glob("*.json"))
    return lineups + events


def _source_from_path(path: Path) -> str:
    parts = {part.lower() for part in path.parts}
    if "lineups" in parts:
        return "statsbomb_lineups"
    if "events" in parts:
        return "statsbomb_events"
    return "statsbomb_raw"


def _search_nested_keys(payload: object) -> list[dict[str, str]]:
    matches = {}

    def walk(value: object, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                key_text = str(key)
                key_lower = key_text.lower()
                matched_terms = [
                    term for term in RAW_SEARCH_TERMS if term in key_lower
                ]
                child_path = f"{path}.{key_text}" if path else key_text

                if matched_terms:
                    matches[(child_path, key_text)] = {
                        "matched_term": ", ".join(matched_terms),
                        "field_path": child_path,
                        "field_name": key_text,
                        "sample_value": _sample_value(child),
                    }

                walk(child, child_path)
        elif isinstance(value, list):
            for child in value:
                walk(child, f"{path}[]")

    walk(payload, "")
    return list(matches.values())


def _sample_value(value: object) -> str:
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    text = text.replace("\n", " ")
    return text[:160]


def _metadata_use(field_name: str, field_path: str) -> str:
    lower = f"{field_path}.{field_name}".lower()
    if "pass_height" in lower:
        return "event pass-height field, not player height"
    if any(term in lower for term in ["height", "weight", "birth", "preferred_foot", "nationality"]):
        return "potential player metadata"
    if "country" in lower:
        return "usable country metadata"
    if "foot" in lower:
        return "action body-part field, not preferred foot"
    return "not usable"


def try_load_wyscout(path: Path) -> tuple[pd.DataFrame | None, dict[str, object]]:
    if not path.exists():
        return None, {
            "available": False,
            "path": str(path),
            "row_count": 0,
            "message": "No local Wyscout player metadata file found.",
        }

    metadata = load_wyscout_player_metadata(path)
    return metadata, {
        "available": True,
        "path": str(path),
        "row_count": len(metadata),
        "columns": list(metadata.columns),
        "message": "Loaded local Wyscout player metadata.",
    }


def build_candidate_matches(
    player_features: pd.DataFrame, wyscout_metadata: pd.DataFrame | None
) -> pd.DataFrame:
    if wyscout_metadata is None:
        return pd.DataFrame(columns=CANDIDATE_MATCH_COLUMNS)
    return create_name_match_candidates(player_features, wyscout_metadata)


def build_summary(
    player_features: pd.DataFrame, player_match_features: pd.DataFrame
) -> dict[str, object]:
    return {
        "player_features_rows": len(player_features),
        "player_match_features_rows": len(player_match_features),
        "player_features_columns": len(player_features.columns),
        "player_match_features_columns": len(player_match_features.columns),
        "unique_players": _nunique_if_present(player_features, "player_id"),
        "unique_teams": _nunique_if_present(player_features, "team"),
        "unique_matches": _nunique_if_present(player_match_features, "match_id"),
        "player_minutes_distribution": _describe_if_present(player_features, "minutes"),
        "player_match_minutes_distribution": _describe_if_present(
            player_match_features, "minutes"
        ),
    }


def _nunique_if_present(df: pd.DataFrame, column: str) -> int | None:
    if column not in df.columns:
        return None
    return int(df[column].nunique(dropna=True))


def _describe_if_present(df: pd.DataFrame, column: str) -> dict[str, float]:
    if column not in df.columns:
        return {}
    description = df[column].describe()
    return {index: round(float(value), 2) for index, value in description.items()}


def render_data_audit_markdown(
    summary: dict[str, object],
    player_features: pd.DataFrame,
    player_match_features: pd.DataFrame,
    missingness: pd.DataFrame,
    metadata_audit: pd.DataFrame,
    raw_field_audit: pd.DataFrame,
    wyscout_status: dict[str, object],
    candidate_matches: pd.DataFrame,
    output_paths: dict[str, Path],
) -> str:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    statsbomb_metadata_answer = _statsbomb_metadata_answer(metadata_audit)
    raw_evidence = _raw_evidence_markdown(raw_field_audit)

    return f"""# Data Audit

Generated: {generated}

## Summary

- `player_features.csv`: {summary["player_features_rows"]} rows, {summary["player_features_columns"]} columns.
- `player_match_features.csv`: {summary["player_match_features_rows"]} rows, {summary["player_match_features_columns"]} columns.
- Unique players: {summary["unique_players"]}.
- Unique teams: {summary["unique_teams"]}.
- Unique matches: {summary["unique_matches"]}.

## Columns

`player_features.csv`

```text
{", ".join(player_features.columns)}
```

`player_match_features.csv`

```text
{", ".join(player_match_features.columns)}
```

## Minutes Distribution

Player-level minutes:

{_dict_to_markdown_table(summary["player_minutes_distribution"])}

Player-match minutes:

{_dict_to_markdown_table(summary["player_match_minutes_distribution"])}

## Metadata Usefulness

{_df_to_markdown_table(metadata_audit)}

{statsbomb_metadata_answer}

## StatsBomb Raw Metadata Proof

Searched cached raw lineup and event JSON for these terms:

```text
{", ".join(RAW_SEARCH_TERMS)}
```

{raw_evidence}

Interpretation:

- `country` is present in StatsBomb lineups and is useful.
- `main_position` is derived from StatsBomb lineup position intervals and is useful.
- Height, weight, birth date, and preferred foot are not present as useful player metadata in the cached StatsBomb lineup or event data.
- Some event fields contain `foot`, but those describe action body parts such as clearances or pass body parts, not a player's preferred foot.

## Wyscout Metadata Option

- Local file path expected: `{wyscout_status["path"]}`.
- Available now: {wyscout_status["available"]}.
- Rows loaded: {wyscout_status["row_count"]}.
- Status: {wyscout_status["message"]}
- Candidate StatsBomb-Wyscout name matches saved: {len(candidate_matches)} rows.

The Wyscout loader is ready to extract `wyId`, names, `birthDate`, `foot`, `height`, `weight`, birth/passport areas, role, and current team ids from `data/external/wyscout_players.json` when that file is added.

## Name Matching Risk

StatsBomb player ids and Wyscout `wyId` values are different identifier systems. A reliable merge needs an explicit crosswalk or very careful manual review. Fuzzy name matching can produce wrong player links for duplicate names, accents, initials, abbreviations, and players with the same or similar names.

The audit script therefore saves candidate matches only and does not write Wyscout metadata back into `player_features.csv`.

## Recommendation

Use both sources, with a clear split:

- Keep StatsBomb Open Data as the validated event-feature baseline from Phase 1.
- For the historical archetype dataset used before clustering, prefer switching to Wyscout public data once the local files are available, because Wyscout can provide event data and player metadata in the same ecosystem.
- Do not fuzzy-merge physical metadata into the StatsBomb features yet. Use candidate match tables for review only unless a high-confidence id crosswalk is found.

This corresponds most closely to option B for the historical modeling dataset, while preserving the existing StatsBomb pipeline as a reference and fallback.

## Saved Outputs

- Missingness table: `{output_paths["missingness"]}`
- Metadata audit table: `{output_paths["metadata_audit"]}`
- StatsBomb-Wyscout candidate matches: `{output_paths["candidate_matches"]}`
"""


def _statsbomb_metadata_answer(metadata_audit: pd.DataFrame) -> str:
    fields = {
        row["metadata_field"]: row for _, row in metadata_audit.iterrows()
    }
    lines = ["StatsBomb useful metadata status:"]
    for field in ["height", "weight", "birth_date", "foot", "country", "position"]:
        row = fields[field]
        lines.append(
            f"- `{field}`: useful={row['useful']}, source_column={row['source_column']}, "
            f"non_missing={row['non_missing_count']}."
        )
    return "\n".join(lines)


def _raw_evidence_markdown(raw_field_audit: pd.DataFrame) -> str:
    if raw_field_audit.empty:
        return "No matching raw lineup/event fields were found."

    display = raw_field_audit[
        ["source", "matched_term", "field_path", "sample_value", "metadata_use"]
    ].head(30)
    return _df_to_markdown_table(display)


def _dict_to_markdown_table(values: dict[str, float]) -> str:
    if not values:
        return "No minutes column found."
    rows = [{"metric": key, "value": value} for key, value in values.items()]
    return _df_to_markdown_table(pd.DataFrame(rows))


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"

    columns = list(df.columns)
    header = "| " + " | ".join(_escape_markdown_cell(column) for column in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for _, row in df.iterrows():
        rows.append(
            "| "
            + " | ".join(_escape_markdown_cell(row[column]) for column in columns)
            + " |"
        )
    return "\n".join([header, separator] + rows)


def _escape_markdown_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def print_audit_summary(
    summary: dict[str, object],
    player_features: pd.DataFrame,
    player_match_features: pd.DataFrame,
    metadata_audit: pd.DataFrame,
    raw_field_audit: pd.DataFrame,
    wyscout_status: dict[str, object],
    output_paths: dict[str, Path],
) -> None:
    print("Data audit complete.\n")
    print("Row counts:")
    print(f"- player_features.csv: {summary['player_features_rows']}")
    print(f"- player_match_features.csv: {summary['player_match_features_rows']}")
    print("\nColumn lists:")
    print(f"- player_features.csv: {list(player_features.columns)}")
    print(f"- player_match_features.csv: {list(player_match_features.columns)}")
    print("\nCore counts:")
    print(f"- unique players: {summary['unique_players']}")
    print(f"- unique teams: {summary['unique_teams']}")
    print(f"- matches: {summary['unique_matches']}")
    print("\nPlayer-level minutes distribution:")
    print(pd.Series(summary["player_minutes_distribution"]).to_string())
    print("\nMetadata audit:")
    print(metadata_audit.to_string(index=False))
    print("\nStatsBomb raw field proof:")
    if raw_field_audit.empty:
        print("- No matching raw fields found.")
    else:
        print(
            raw_field_audit[
                ["source", "matched_term", "field_path", "sample_value", "metadata_use"]
            ]
            .head(30)
            .to_string(index=False)
        )
    print("\nWyscout status:")
    print(f"- {wyscout_status['message']}")
    print(f"- expected path: {wyscout_status['path']}")
    print("\nSaved outputs:")
    for label, path in output_paths.items():
        print(f"- {label}: {path}")


if __name__ == "__main__":
    main()
