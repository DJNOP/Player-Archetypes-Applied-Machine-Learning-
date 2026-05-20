import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DOCS_DIR,
    EXTERNAL_DATA_DIR,
    LATEST_TABLES_DIR,
    PROCESSED_DATA_DIR,
    WYSCOUT_PROCESSED_DATA_DIR,
)
from src.current_player_matching import (  # noqa: E402
    MIN_OVERLAP_FEATURES,
    build_archetype_matching_prototypes,
    build_current_player_feature_mapping,
    match_current_players_to_archetypes,
    validate_current_player_input_file,
    write_missing_current_data_doc,
)
from src.player_matching import current_player_template_columns  # noqa: E402


CURRENT_INPUT_PATH = EXTERNAL_DATA_DIR / "current_players" / "current_player_features.csv"
CURRENT_PROCESSED_DIR = PROCESSED_DATA_DIR / "current_players"
MATCHES_PATH = CURRENT_PROCESSED_DIR / "current_players_archetype_matches.csv"
WYSCOUT_PLAYERS_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_labeled_wyscout.csv"
ZSCORES_PATH = LATEST_TABLES_DIR / "final_wyscout_archetype_feature_zscores.csv"
MISSING_DOC_PATH = DOCS_DIR / "CURRENT_PLAYER_DATA_MISSING.md"
REPORT_PATH = DOCS_DIR / "CURRENT_PLAYER_MATCHING_REPORT.md"


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CURRENT_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    result, validation, current_data = validate_current_player_input_file(CURRENT_INPUT_PATH)
    validation.to_csv(LATEST_TABLES_DIR / "current_player_input_validation.csv", index=False)

    prototypes, global_stats = build_prototypes()
    prototypes.to_csv(LATEST_TABLES_DIR / "archetype_matching_prototypes.csv", index=False)
    prototype_features = sorted(prototypes["feature"].unique())

    if current_data is None:
        write_missing_current_data_doc(MISSING_DOC_PATH, CURRENT_INPUT_PATH)
        empty_mapping = build_current_player_feature_mapping(
            pd.DataFrame(columns=current_player_template_columns()),
            prototype_features=prototype_features,
        )
        empty_mapping.to_csv(LATEST_TABLES_DIR / "current_player_feature_mapping.csv", index=False)
        write_report_missing(result.message, prototypes, None, None)
        print("Current-player matching not run because current-player data is missing.\n")
        print(f"Expected file: {CURRENT_INPUT_PATH}")
        print(f"Missing-data note: {MISSING_DOC_PATH}")
        return

    mapping = build_current_player_feature_mapping(current_data, prototype_features=prototype_features)
    mapping.to_csv(LATEST_TABLES_DIR / "current_player_feature_mapping.csv", index=False)

    if not result.valid:
        write_report_missing(result.message, prototypes, mapping, None)
        print("Current-player matching not run because validation failed.\n")
        print(result.message)
        print(f"Validation table: {LATEST_TABLES_DIR / 'current_player_input_validation.csv'}")
        return

    try:
        matches, quality = match_current_players_to_archetypes(
            current_players=current_data,
            prototypes=prototypes,
            global_stats=global_stats,
            feature_mapping=mapping,
        )
    except ValueError as exc:
        quality = pd.DataFrame(
            [
                {
                    "metric": "matching_status",
                    "value": "not_run",
                    "notes": str(exc),
                }
            ]
        )
        quality.to_csv(LATEST_TABLES_DIR / "current_player_archetype_match_quality.csv", index=False)
        write_report_missing(str(exc), prototypes, mapping, quality)
        print("Current-player matching not run.\n")
        print(str(exc))
        return

    matches.to_csv(MATCHES_PATH, index=False)
    quality.to_csv(LATEST_TABLES_DIR / "current_player_archetype_match_quality.csv", index=False)
    write_report_matches(current_data, mapping, matches, quality)

    overlap_count = int(quality.loc[quality["metric"] == "overlap_feature_count", "value"].iloc[0])
    print("Current-player archetype matching complete.\n")
    print(f"Current-player rows: {len(matches)}")
    print(f"Overlapping features used: {overlap_count}")
    if overlap_count < MIN_OVERLAP_FEATURES:
        print(f"Warning: fewer than {MIN_OVERLAP_FEATURES} overlapping features were available.")
    print(f"Matches: {MATCHES_PATH}")
    print(f"Quality table: {LATEST_TABLES_DIR / 'current_player_archetype_match_quality.csv'}")


def build_prototypes() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not WYSCOUT_PLAYERS_PATH.exists():
        raise FileNotFoundError(f"Missing Wyscout archetype player table: {WYSCOUT_PLAYERS_PATH}")
    players = pd.read_csv(WYSCOUT_PLAYERS_PATH)
    zscores = pd.read_csv(ZSCORES_PATH) if ZSCORES_PATH.exists() else None
    return build_archetype_matching_prototypes(players, zscores=zscores)


def write_report_missing(
    message: str,
    prototypes: pd.DataFrame,
    mapping: pd.DataFrame | None,
    quality: pd.DataFrame | None,
) -> None:
    overlap = 0
    if mapping is not None and not mapping.empty:
        overlap = int((mapping["used_in_matching_yes_no"] == "yes").sum())
    report = f"""# Current Player Matching Report

## Status

Current-player matching was not run.

Reason:

{message}

Expected input file:

`{CURRENT_INPUT_PATH}`

The archetype prototype table was still built from frozen Wyscout archetypes:

- Prototype rows: {len(prototypes)}
- Archetypes: {prototypes['final_manual_label'].nunique() if not prototypes.empty else 0}
- Overlapping current-player features available: {overlap}

## What Is Needed

Add a documented current-player feature CSV at the expected path with the required metadata columns and as many matching performance columns as possible. Do not claim current-player status unless the source and season are documented.

No betting odds or gambling data should be included.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def write_report_matches(
    current_data: pd.DataFrame,
    mapping: pd.DataFrame,
    matches: pd.DataFrame,
    quality: pd.DataFrame,
) -> None:
    used_features = mapping.loc[mapping["used_in_matching_yes_no"] == "yes", "mapped_project_feature"].dropna().unique().tolist()
    confidence = matches["confidence_flag"].value_counts().to_dict()
    season_statuses = sorted(str(value) for value in current_data.get("source_season_status", pd.Series(dtype=str)).dropna().unique())
    report = f"""# Current Player Matching Report

## Status

Current-player archetype matches were produced from:

`{CURRENT_INPUT_PATH}`

Rows in input: {len(current_data)}
Rows matched: {len(matches)}

Currentness documentation present: {'yes' if any(column in current_data.columns for column in ['source', 'source_name', 'source_url', 'data_source']) else 'no'}

Source season status: {', '.join(season_statuses) if season_statuses else 'not documented'}

If the source season status is `recent_not_current`, downstream squads must be described as recent-player candidates, not a true current-player dream team.

## Feature Overlap

Overlapping features used for matching: {len(used_features)}

{format_bullets(used_features)}

## Match Quality

{format_quality_table(quality)}

Confidence flags:

{format_dict(confidence)}

## Limitations

- Matching aggregate/current data to Wyscout event archetypes is approximate.
- Physical metadata is retained for interpretation but is not the main matching signal.
- Country and nationality are not used.
- Team success, standings, points, and rank are not used.
- No betting odds or gambling data are used.
- Do not claim players are current unless the source and season are documented.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def format_bullets(values: list[str]) -> str:
    if not values:
        return "- No overlapping features were available."
    return "\n".join(f"- `{value}`" for value in values)


def format_dict(values: dict[str, int]) -> str:
    if not values:
        return "- No matches."
    return "\n".join(f"- {key}: {value}" for key, value in values.items())


def format_quality_table(quality: pd.DataFrame) -> str:
    if quality.empty:
        return "- No quality metrics were produced."
    return "\n".join(
        f"- {row['metric']}: {row['value']} ({row['notes']})"
        for _, row in quality.iterrows()
    )


if __name__ == "__main__":
    main()
