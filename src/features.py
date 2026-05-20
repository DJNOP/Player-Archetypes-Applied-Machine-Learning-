import math
from collections.abc import Iterable

import numpy as np
import pandas as pd


ACTION_COLUMNS = [
    "passes",
    "completed_passes",
    "carries",
    "shots",
    "goals",
    "xg",
    "dribbles",
    "completed_dribbles",
    "duels",
    "duels_won",
    "tackles",
    "pressures",
    "interceptions",
    "ball_recoveries",
    "blocks",
    "clearances",
    "fouls_committed",
    "assists",
    "shot_assists",
]


COUNT_COLUMNS = [column for column in ACTION_COLUMNS if column != "xg"]
PER90_COLUMNS = [f"{column}_per90" for column in ACTION_COLUMNS]


def _require_columns(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _to_int(value: object, field_name: str) -> int:
    if _is_missing(value):
        raise ValueError(f"Missing required integer value for {field_name}.")
    return int(value)


def _event_time_minutes(row: pd.Series) -> float:
    minute = float(row["minute"]) if not _is_missing(row["minute"]) else 0.0
    second = float(row["second"]) if not _is_missing(row["second"]) else 0.0
    return minute + second / 60.0


def _clock_to_minutes(value: object) -> float | None:
    if _is_missing(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value)
    if ":" not in text:
        return float(text)

    minute_text, second_text = text.split(":", maxsplit=1)
    return float(minute_text) + float(second_text) / 60.0


def _trueish(value: object) -> bool:
    if _is_missing(value):
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _trueish_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[column].map(_trueish)


def calculate_match_end_minute(events: pd.DataFrame) -> float:
    _require_columns(events, ["minute", "second", "period"], "events")

    event_times = events.apply(_event_time_minutes, axis=1)
    max_event_time = float(event_times.max())
    max_period = int(pd.to_numeric(events["period"], errors="coerce").max())

    # Keep substitutions near the final whistle from becoming zero-minute cameos.
    expected_end_by_period = {1: 45.0, 2: 90.0, 3: 105.0, 4: 120.0}
    expected_end = expected_end_by_period.get(min(max_period, 4), 90.0)
    return max(max_event_time, expected_end)


def extract_lineup_metadata(
    lineups: dict[str, pd.DataFrame], match_id: int, match_end_minute: float
) -> pd.DataFrame:
    rows = []

    for team, lineup in lineups.items():
        for _, player in lineup.iterrows():
            positions = player.get("positions", [])
            rows.append(
                {
                    "match_id": match_id,
                    "team": team,
                    "player_id": _to_int(player.get("player_id"), "lineup player_id"),
                    "player_name": player.get("player_name"),
                    "country": player.get("country"),
                    "height": _first_available(player, ["height", "player_height"]),
                    "weight": _first_available(player, ["weight", "player_weight"]),
                    "birth_date": _first_available(
                        player, ["birth_date", "player_birth_date"]
                    ),
                    "main_position": _main_position_from_positions(
                        positions, match_end_minute
                    ),
                }
            )

    metadata = pd.DataFrame(rows)
    _require_columns(
        metadata,
        [
            "match_id",
            "team",
            "player_id",
            "player_name",
            "country",
            "height",
            "weight",
            "birth_date",
            "main_position",
        ],
        "lineup metadata",
    )
    return metadata


def _first_available(row: pd.Series, columns: list[str]) -> object:
    for column in columns:
        if column in row.index and not _is_missing(row[column]):
            return row[column]
    return pd.NA


def _main_position_from_positions(
    positions: object, match_end_minute: float
) -> str | pd._libs.missing.NAType:
    if not isinstance(positions, list) or len(positions) == 0:
        return pd.NA

    best_position = None
    best_minutes = -1.0

    for position in positions:
        if not isinstance(position, dict):
            continue

        start = _clock_to_minutes(position.get("from")) or 0.0
        end = _clock_to_minutes(position.get("to"))
        if end is None:
            end = match_end_minute

        duration = max(0.0, end - start)
        if duration > best_minutes:
            best_minutes = duration
            best_position = position.get("position")

    return best_position if best_position is not None else pd.NA


def estimate_player_minutes(events: pd.DataFrame, match_end_minute: float) -> pd.DataFrame:
    _require_columns(
        events,
        [
            "match_id",
            "team",
            "team_id",
            "type",
            "tactics",
            "player",
            "player_id",
            "substitution_replacement",
            "substitution_replacement_id",
            "minute",
            "second",
        ],
        "events",
    )

    match_ids = events["match_id"].dropna().unique()
    if len(match_ids) != 1:
        raise ValueError(f"Expected one match_id in events, found {len(match_ids)}.")
    match_id = int(match_ids[0])

    entries: dict[tuple[int, str, int], dict[str, object]] = {}
    starting_rows = events[events["type"] == "Starting XI"]
    if len(starting_rows) != 2:
        raise ValueError(
            f"Expected two Starting XI events for match {match_id}, found {len(starting_rows)}."
        )

    for _, row in starting_rows.iterrows():
        tactics = row["tactics"]
        if not isinstance(tactics, dict) or "lineup" not in tactics:
            raise ValueError(f"Starting XI event for match {match_id} has no lineup.")

        lineup = tactics["lineup"]
        if len(lineup) != 11:
            raise ValueError(
                f"Expected 11 starters for {row['team']} in match {match_id}, found {len(lineup)}."
            )

        for player in lineup:
            player_id = _to_int(player["player"]["id"], "starter player_id")
            key = (match_id, row["team"], player_id)
            if key in entries:
                raise ValueError(f"Duplicate starter found for key {key}.")

            entries[key] = {
                "match_id": match_id,
                "team": row["team"],
                "team_id": _to_int(row["team_id"], "team_id"),
                "player_id": player_id,
                "player_name_from_events": player["player"]["name"],
                "start_minute": 0.0,
                "end_minute": match_end_minute,
                "started": 1,
            }

    substitution_rows = events[events["type"] == "Substitution"].sort_values(
        ["minute", "second", "index"]
    )

    for _, row in substitution_rows.iterrows():
        team = row["team"]
        substitution_time = _event_time_minutes(row)
        player_off_id = _to_int(row["player_id"], "substituted-off player_id")
        player_on_id = _to_int(
            row["substitution_replacement_id"], "substitution_replacement_id"
        )

        off_key = (match_id, team, player_off_id)
        if off_key not in entries:
            raise ValueError(
                f"Substituted-off player {player_off_id} was not already on the pitch "
                f"in match {match_id}."
            )
        entries[off_key]["end_minute"] = min(
            float(entries[off_key]["end_minute"]), substitution_time
        )

        on_key = (match_id, team, player_on_id)
        if on_key not in entries:
            entries[on_key] = {
                "match_id": match_id,
                "team": team,
                "team_id": _to_int(row["team_id"], "team_id"),
                "player_id": player_on_id,
                "player_name_from_events": row["substitution_replacement"],
                "start_minute": substitution_time,
                "end_minute": match_end_minute,
                "started": 0,
            }

    minutes = pd.DataFrame(entries.values())
    minutes["minutes"] = minutes["end_minute"] - minutes["start_minute"]

    if (minutes["minutes"] <= 0).any():
        bad_rows = minutes.loc[
            minutes["minutes"] <= 0,
            ["match_id", "team", "player_id", "player_name_from_events", "minutes"],
        ]
        raise ValueError(f"Found non-positive player minutes:\n{bad_rows}")

    return minutes.drop(columns=["start_minute", "end_minute"])


def build_event_counts(events: pd.DataFrame) -> pd.DataFrame:
    _require_columns(events, ["match_id", "team", "player_id", "type"], "events")
    _require_detail_columns(events)

    work = events.dropna(subset=["player_id"]).copy()
    if work.empty:
        return pd.DataFrame(columns=["match_id", "team", "player_id"] + ACTION_COLUMNS)

    work["player_id"] = work["player_id"].astype(int)
    event_type = work["type"].fillna("")

    pass_outcome = work.get("pass_outcome", pd.Series(pd.NA, index=work.index))
    shot_outcome = work.get("shot_outcome", pd.Series(pd.NA, index=work.index))
    dribble_outcome = work.get("dribble_outcome", pd.Series(pd.NA, index=work.index))
    duel_outcome = work.get("duel_outcome", pd.Series(pd.NA, index=work.index))
    duel_type = work.get("duel_type", pd.Series(pd.NA, index=work.index))

    work["passes"] = event_type.eq("Pass").astype(int)
    work["completed_passes"] = (event_type.eq("Pass") & pass_outcome.isna()).astype(int)
    work["carries"] = event_type.eq("Carry").astype(int)
    work["shots"] = event_type.eq("Shot").astype(int)
    work["goals"] = (event_type.eq("Shot") & shot_outcome.eq("Goal")).astype(int)
    work["xg"] = np.where(
        event_type.eq("Shot"),
        pd.to_numeric(
            work.get("shot_statsbomb_xg", pd.Series(0.0, index=work.index)),
            errors="coerce",
        ).fillna(0.0),
        0.0,
    )
    work["dribbles"] = event_type.eq("Dribble").astype(int)
    work["completed_dribbles"] = (
        event_type.eq("Dribble") & dribble_outcome.eq("Complete")
    ).astype(int)
    work["duels"] = event_type.eq("Duel").astype(int)
    work["duels_won"] = (
        event_type.eq("Duel")
        & duel_outcome.isin(["Won", "Success In Play", "Success Out"])
    ).astype(int)
    work["tackles"] = (event_type.eq("Duel") & duel_type.eq("Tackle")).astype(int)
    work["pressures"] = event_type.eq("Pressure").astype(int)
    work["interceptions"] = event_type.eq("Interception").astype(int)
    work["ball_recoveries"] = event_type.eq("Ball Recovery").astype(int)
    work["blocks"] = event_type.eq("Block").astype(int)
    work["clearances"] = event_type.eq("Clearance").astype(int)
    work["fouls_committed"] = event_type.eq("Foul Committed").astype(int)
    work["assists"] = (event_type.eq("Pass") & _trueish_series(work, "pass_goal_assist")).astype(int)
    work["shot_assists"] = (
        event_type.eq("Pass") & _trueish_series(work, "pass_shot_assist")
    ).astype(int)

    counts = (
        work.groupby(["match_id", "team", "player_id"], as_index=False)[ACTION_COLUMNS]
        .sum()
        .sort_values(["match_id", "team", "player_id"])
    )
    return counts


def _require_detail_columns(events: pd.DataFrame) -> None:
    checks = {
        "Pass": ["pass_outcome"],
        "Shot": ["shot_outcome", "shot_statsbomb_xg"],
        "Dribble": ["dribble_outcome"],
        "Duel": ["duel_outcome", "duel_type"],
    }

    for event_type, columns in checks.items():
        if (events["type"] == event_type).any():
            _require_columns(events, columns, f"{event_type} events")


def add_per90_columns(df: pd.DataFrame, minutes_column: str = "minutes") -> pd.DataFrame:
    _require_columns(df, [minutes_column] + ACTION_COLUMNS, "feature table")

    if (df[minutes_column] <= 0).any():
        raise ValueError(f"Cannot compute per-90 features with non-positive {minutes_column}.")

    result = df.copy()
    for column in ACTION_COLUMNS:
        result[f"{column}_per90"] = result[column] / result[minutes_column] * 90.0
    return result


def build_player_match_features(
    events: pd.DataFrame, lineups: dict[str, pd.DataFrame], match_row: pd.Series
) -> pd.DataFrame:
    match_id = int(match_row["match_id"])
    match_end_minute = calculate_match_end_minute(events)
    minutes = estimate_player_minutes(events, match_end_minute)
    metadata = extract_lineup_metadata(lineups, match_id, match_end_minute)
    counts = build_event_counts(events)

    features = minutes.merge(
        metadata,
        on=["match_id", "team", "player_id"],
        how="left",
        suffixes=("", "_lineup"),
    )

    missing_metadata = features["player_name"].isna()
    if missing_metadata.any():
        missing = features.loc[missing_metadata, ["match_id", "team", "player_id"]]
        raise ValueError(f"Missing lineup metadata for players:\n{missing}")

    features["player_name"] = features["player_name"].fillna(
        features["player_name_from_events"]
    )
    features = features.drop(columns=["player_name_from_events"])

    features = features.merge(
        counts, on=["match_id", "team", "player_id"], how="left"
    )
    for column in ACTION_COLUMNS:
        features[column] = features[column].fillna(0)

    features = _add_match_metadata(features, match_row)
    features = add_per90_columns(features)

    ordered_columns = [
        "match_id",
        "match_date",
        "competition",
        "season",
        "team",
        "opponent",
        "team_id",
        "player_id",
        "player_name",
        "country",
        "height",
        "weight",
        "birth_date",
        "main_position",
        "started",
        "minutes",
    ] + ACTION_COLUMNS + PER90_COLUMNS

    return features[ordered_columns].sort_values(["match_id", "team", "player_id"])


def _add_match_metadata(features: pd.DataFrame, match_row: pd.Series) -> pd.DataFrame:
    result = features.copy()

    home_team = match_row.get("home_team")
    away_team = match_row.get("away_team")
    opponent_map = {home_team: away_team, away_team: home_team}

    result["match_date"] = match_row.get("match_date")
    result["competition"] = match_row.get("competition_name", "FIFA World Cup")
    result["season"] = match_row.get("season", "2022")
    result["opponent"] = result["team"].map(opponent_map)

    if result["opponent"].isna().any():
        missing_teams = sorted(result.loc[result["opponent"].isna(), "team"].unique())
        raise ValueError(
            f"Could not infer opponent for teams in match {match_row.get('match_id')}: "
            f"{missing_teams}"
        )

    return result


def aggregate_player_features(player_match_features: pd.DataFrame) -> pd.DataFrame:
    _require_columns(
        player_match_features,
        [
            "player_id",
            "player_name",
            "team",
            "country",
            "height",
            "weight",
            "birth_date",
            "main_position",
            "match_id",
            "started",
            "minutes",
        ]
        + ACTION_COLUMNS,
        "player-match features",
    )

    if player_match_features.empty:
        raise ValueError("Cannot aggregate an empty player-match feature table.")

    metadata_columns = [
        "player_id",
        "player_name",
        "team",
        "country",
        "height",
        "weight",
        "birth_date",
        "main_position",
    ]

    # Pick the row where the player played the most minutes as the representative metadata row.
    metadata = (
        player_match_features.sort_values(["player_id", "minutes"], ascending=[True, False])
        .drop_duplicates("player_id")[metadata_columns]
        .copy()
    )

    totals = player_match_features.groupby("player_id", as_index=False).agg(
        matches_played=("match_id", "nunique"),
        starts=("started", "sum"),
        minutes=("minutes", "sum"),
        **{column: (column, "sum") for column in ACTION_COLUMNS},
    )

    player_features = metadata.merge(totals, on="player_id", how="inner")
    player_features = add_per90_columns(player_features)

    ordered_columns = metadata_columns + [
        "matches_played",
        "starts",
        "minutes",
    ] + ACTION_COLUMNS + PER90_COLUMNS

    return player_features[ordered_columns].sort_values(
        ["team", "main_position", "player_name"]
    )

