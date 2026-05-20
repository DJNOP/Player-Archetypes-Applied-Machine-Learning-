import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.wyscout_features import (  # noqa: E402
    WYSCOUT_ACTION_COLUMNS,
    calculate_age,
    calculate_reference_date,
    count_player_events_by_group,
    estimate_player_minutes_by_team,
)
from src.wyscout_loader import (  # noqa: E402
    list_available_competitions,
    load_events,
    load_matches,
    load_player_metadata,
    load_teams,
)


FEATURES_PATH = (
    WYSCOUT_PROCESSED_DATA_DIR / "player_features_wyscout_all_competitions.csv"
)
COUNTS_PATH = (
    WYSCOUT_PROCESSED_DATA_DIR / "player_event_counts_wyscout_all_competitions.csv"
)
SUMMARY_PATH = TABLES_DIR / "wyscout_all_competitions_summary.csv"
MISSINGNESS_PATH = TABLES_DIR / "wyscout_all_competitions_missingness.csv"


def main() -> None:
    WYSCOUT_PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    competitions = list_available_competitions()
    if not competitions:
        raise FileNotFoundError(
            "No Wyscout competitions found. Run scripts/00_download_wyscout_public.py first."
        )

    players = load_player_metadata()
    teams = load_teams()
    teams_lookup = build_team_lookup(teams)

    all_counts = []
    all_minutes = []
    summary_rows = []
    reference_dates = {}

    for competition in competitions:
        print(f"Processing {competition}...")
        matches = load_matches(competition)
        events = load_events(competition)
        events = events.copy()
        events["competition"] = competition

        counts = count_player_events_by_group(
            events, ["competition", "player_id", "team_id"]
        )
        minutes = estimate_player_minutes_by_team(matches, events, competition)
        reference_dates[competition] = calculate_reference_date(matches)

        all_counts.append(counts)
        all_minutes.append(minutes)
        summary_rows.append(
            {
                "competition": competition,
                "matches": len(matches),
                "events": len(events),
                "player_team_rows_with_events": len(counts),
                "player_team_rows_with_minutes": len(minutes),
                "unique_players_in_events": counts["player_id"].nunique(),
                "unique_teams_in_events": counts["team_id"].nunique(),
            }
        )

    event_counts = pd.concat(all_counts, ignore_index=True)
    minutes = pd.concat(all_minutes, ignore_index=True)
    event_counts.to_csv(COUNTS_PATH, index=False)

    features = event_counts.merge(
        minutes,
        on=["competition", "player_id", "team_id"],
        how="left",
    )
    features = features[pd.to_numeric(features["minutes"], errors="coerce") > 0].copy()

    features = features.merge(
        players,
        left_on="player_id",
        right_on="wyId",
        how="left",
    )
    features = features.merge(teams_lookup, on="team_id", how="left")

    features["fullName"] = features.apply(build_full_name, axis=1)
    features["age_at_competition_midpoint"] = features.apply(
        lambda row: calculate_age_for_competition(row, reference_dates), axis=1
    )
    features["feature_normalization"] = "per90"
    features["row_key"] = (
        features["player_id"].astype(str)
        + "__"
        + features["competition"].astype(str)
        + "__"
        + features["team_id"].astype(str)
    )

    for column in WYSCOUT_ACTION_COLUMNS:
        features[f"{column}_per90"] = np.where(
            features["minutes"] > 0,
            features[column] / features["minutes"] * 90.0,
            0.0,
        )

    features = order_columns(features)
    features.to_csv(FEATURES_PATH, index=False)

    summary = pd.DataFrame(summary_rows)
    summary.loc["total"] = {
        "competition": "TOTAL",
        "matches": summary["matches"].sum(),
        "events": summary["events"].sum(),
        "player_team_rows_with_events": summary["player_team_rows_with_events"].sum(),
        "player_team_rows_with_minutes": summary["player_team_rows_with_minutes"].sum(),
        "unique_players_in_events": event_counts["player_id"].nunique(),
        "unique_teams_in_events": event_counts["team_id"].nunique(),
    }
    summary.to_csv(SUMMARY_PATH, index=False)
    build_missingness_table(features).to_csv(MISSINGNESS_PATH, index=False)

    print("\nAll-competition Wyscout feature build complete.")
    print(f"Competitions processed: {', '.join(competitions)}")
    print(f"Matches processed: {int(summary.loc['total', 'matches'])}")
    print(f"Events processed: {int(summary.loc['total', 'events'])}")
    print(f"Player rows produced: {len(features)}")
    print(f"Unique players: {features['player_id'].nunique()}")
    print("\nMinutes distribution:")
    print(features["minutes"].describe().to_string())
    print("\nSaved outputs:")
    for path in [FEATURES_PATH, COUNTS_PATH, SUMMARY_PATH, MISSINGNESS_PATH]:
        print(f"- {path}")


def build_team_lookup(teams: pd.DataFrame) -> pd.DataFrame:
    lookup = teams[["wyId", "name", "officialName"]].copy()
    lookup = lookup.rename(
        columns={
            "wyId": "team_id",
            "name": "team_name",
            "officialName": "team_official_name",
        }
    )
    lookup["team_id"] = pd.to_numeric(lookup["team_id"], errors="coerce").astype("Int64")
    return lookup


def build_full_name(row: pd.Series) -> str:
    parts = [row.get("firstName"), row.get("middleName"), row.get("lastName")]
    full_name = " ".join(
        str(part).strip() for part in parts if not pd.isna(part) and str(part).strip()
    )
    if full_name:
        return full_name
    return row.get("shortName")


def calculate_age_for_competition(
    row: pd.Series, reference_dates: dict[str, object]
) -> object:
    reference_date = reference_dates.get(row["competition"])
    if reference_date is None:
        return pd.NA
    return calculate_age(row.get("birthDate"), reference_date)


def order_columns(features: pd.DataFrame) -> pd.DataFrame:
    metadata_columns = [
        "row_key",
        "competition",
        "player_id",
        "wyId",
        "shortName",
        "fullName",
        "firstName",
        "middleName",
        "lastName",
        "team_id",
        "team_name",
        "team_official_name",
        "role_name",
        "position",
        "foot",
        "height",
        "weight",
        "birthDate",
        "age_at_competition_midpoint",
        "birthArea_name",
        "passportArea_name",
        "currentTeamId",
        "currentNationalTeamId",
        "appearances",
        "minutes",
        "minute_appearances",
        "feature_normalization",
    ]
    per90_columns = [f"{column}_per90" for column in WYSCOUT_ACTION_COLUMNS]
    ordered = [
        column
        for column in metadata_columns + WYSCOUT_ACTION_COLUMNS + per90_columns
        if column in features.columns
    ]
    remaining = [column for column in features.columns if column not in ordered]
    return features[ordered + remaining].sort_values(
        ["competition", "team_name", "role_name", "shortName"]
    )


def build_missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in df.columns:
        missing_count = int(df[column].isna().sum())
        rows.append(
            {
                "column": column,
                "row_count": len(df),
                "missing_count": missing_count,
                "non_missing_count": len(df) - missing_count,
                "missing_pct": round(missing_count / len(df) * 100, 2),
                "unique_non_missing": int(df[column].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_pct", "column"], ascending=[False, True])


if __name__ == "__main__":
    main()

