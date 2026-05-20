import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    TABLES_DIR,
    WYSCOUT_EVENT_COUNTS_PATH,
    WYSCOUT_EXTERNAL_DIR,
    WYSCOUT_PLAYER_FEATURES_PATH,
    WYSCOUT_PROCESSED_DATA_DIR,
)
from src.wyscout_features import (  # noqa: E402
    WYSCOUT_ACTION_COLUMNS,
    build_player_features,
    calculate_reference_date,
    count_player_events,
    estimate_player_minutes,
)
from src.wyscout_loader import (  # noqa: E402
    choose_default_competition,
    list_available_competitions,
    load_events,
    load_matches,
    load_player_metadata,
    normalize_competition_name,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Wyscout player-level feature tables for one competition."
    )
    parser.add_argument("--root", type=Path, default=WYSCOUT_EXTERNAL_DIR)
    parser.add_argument(
        "--competition",
        default=None,
        help="Competition to process, e.g. England or World_Cup. Defaults to England if available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    WYSCOUT_PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    available = list_available_competitions(args.root)
    competition = (
        normalize_competition_name(args.competition)
        if args.competition
        else choose_default_competition(args.root)
    )
    if competition not in available:
        raise ValueError(f"Competition '{competition}' is not available. Available: {available}")

    print(f"Processing Wyscout competition: {competition}")
    players = load_player_metadata(args.root)
    matches = load_matches(competition, args.root)
    events = load_events(competition, args.root)

    event_counts = count_player_events(events)
    minutes = estimate_player_minutes(matches, events)
    reference_date = calculate_reference_date(matches)
    player_features, normalization = build_player_features(
        event_counts=event_counts,
        player_metadata=players,
        minutes=minutes,
        reference_date=reference_date,
    )

    event_counts.to_csv(WYSCOUT_EVENT_COUNTS_PATH, index=False)
    player_features.to_csv(WYSCOUT_PLAYER_FEATURES_PATH, index=False)

    missingness_path = TABLES_DIR / "wyscout_metadata_missingness.csv"
    build_missingness_table(
        player_features,
        [
            "height",
            "weight",
            "foot",
            "birthDate",
            "age_at_competition_midpoint",
            "role_name",
            "birthArea_name",
            "passportArea_name",
        ],
    ).to_csv(missingness_path, index=False)

    summary_path = TABLES_DIR / "wyscout_feature_summary.csv"
    build_feature_summary(player_features, normalization).to_csv(summary_path, index=False)

    print("\nWyscout player feature build complete.")
    print(f"Competition processed: {competition}")
    print(f"Events: {len(events)}")
    print(f"Players with event counts: {len(event_counts)}")
    print(f"Players in feature table: {len(player_features)}")
    print(f"Feature normalization: {normalization}")
    if not minutes.empty:
        print(f"Players with estimated minutes: {len(minutes)}")
    else:
        print("Estimated minutes unavailable; features use per-match normalization.")
    print("\nSaved outputs:")
    print(f"- {WYSCOUT_EVENT_COUNTS_PATH}")
    print(f"- {WYSCOUT_PLAYER_FEATURES_PATH}")
    print(f"- {missingness_path}")
    print(f"- {summary_path}")


def build_missingness_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for column in columns:
        present = column in df.columns
        if present:
            missing_count = int(df[column].isna().sum())
            non_missing_count = int(df[column].notna().sum())
            missing_pct = round(df[column].isna().mean() * 100, 2)
            unique_non_missing = int(df[column].nunique(dropna=True))
        else:
            missing_count = len(df)
            non_missing_count = 0
            missing_pct = 100.0
            unique_non_missing = 0

        rows.append(
            {
                "column": column,
                "present": present,
                "row_count": len(df),
                "missing_count": missing_count,
                "non_missing_count": non_missing_count,
                "missing_pct": missing_pct,
                "unique_non_missing": unique_non_missing,
            }
        )
    return pd.DataFrame(rows)


def build_feature_summary(df: pd.DataFrame, normalization: str) -> pd.DataFrame:
    normalized_columns = [
        f"{column}_{normalization}"
        for column in WYSCOUT_ACTION_COLUMNS
        if f"{column}_{normalization}" in df.columns
    ]

    summaries = []
    count_summary = df[WYSCOUT_ACTION_COLUMNS].describe().T.reset_index(names="feature")
    count_summary.insert(1, "feature_type", "count")
    count_summary.insert(2, "normalization", "none")
    summaries.append(count_summary)

    if normalized_columns:
        normalized_summary = df[normalized_columns].describe().T.reset_index(names="feature")
        normalized_summary.insert(1, "feature_type", "normalized")
        normalized_summary.insert(2, "normalization", normalization)
        summaries.append(normalized_summary)

    return pd.concat(summaries, ignore_index=True)


if __name__ == "__main__":
    main()
