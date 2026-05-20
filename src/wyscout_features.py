import json
from datetime import date

import numpy as np
import pandas as pd


WYSCOUT_ACTION_COLUMNS = [
    "passes",
    "accurate_passes",
    "key_passes",
    "assists",
    "crosses",
    "long_passes",
    "shots",
    "goals",
    "dribbles",
    "successful_dribbles",
    "offensive_duels",
    "duels",
    "defensive_duels",
    "duels_won",
    "tackles",
    "interceptions",
    "clearances",
    "recoveries",
    "fouls_committed",
]


TAG_GOAL = 101
TAG_ASSIST = 301
TAG_KEY_PASS = 302
TAG_DUEL_WON = 703
TAG_ACCURATE = 1801
TAG_INTERCEPTION = 1401
TAG_CLEARANCE = 1501


def inspect_event_schema(events: pd.DataFrame) -> dict[str, object]:
    _require_columns(events, ["eventName", "subEventName"], "Wyscout events")
    return {
        "columns": list(events.columns),
        "event_names": sorted(events["eventName"].dropna().astype(str).unique()),
        "sub_event_names": sorted(events["subEventName"].dropna().astype(str).unique()),
    }


def count_player_events(events: pd.DataFrame) -> pd.DataFrame:
    _require_columns(
        events,
        ["eventName", "subEventName", "playerId", "matchId", "teamId", "tags"],
        "Wyscout events",
    )

    work = events.copy()
    work = work[pd.to_numeric(work["playerId"], errors="coerce").fillna(0).astype(int) > 0]
    if work.empty:
        return pd.DataFrame(columns=["player_id", "appearances"] + WYSCOUT_ACTION_COLUMNS)

    work["player_id"] = pd.to_numeric(work["playerId"], errors="raise").astype(int)
    work["match_id"] = pd.to_numeric(work["matchId"], errors="raise").astype(int)
    work["team_id"] = pd.to_numeric(work["teamId"], errors="coerce")
    work["event_name_lower"] = work["eventName"].fillna("").astype(str).str.lower()
    work["sub_event_name_lower"] = work["subEventName"].fillna("").astype(str).str.lower()
    work["tag_ids"] = work["tags"].map(extract_tag_ids)

    work["passes"] = work["event_name_lower"].eq("pass")
    work["accurate_passes"] = work["passes"] & work["tag_ids"].map(
        lambda tags: TAG_ACCURATE in tags
    )
    work["key_passes"] = work["tag_ids"].map(lambda tags: TAG_KEY_PASS in tags)
    work["assists"] = work["tag_ids"].map(lambda tags: TAG_ASSIST in tags)
    work["crosses"] = work["sub_event_name_lower"].str.contains("cross", na=False)
    work["long_passes"] = work["passes"] & (
        work["sub_event_name_lower"].str.contains("long", na=False)
        | work["sub_event_name_lower"].eq("launch")
    )

    work["shots"] = work["event_name_lower"].eq("shot")
    work["goals"] = work["shots"] & work["tag_ids"].map(lambda tags: TAG_GOAL in tags)

    work["duels"] = work["event_name_lower"].eq("duel")
    work["offensive_duels"] = work["duels"] & work["sub_event_name_lower"].str.contains(
        "attacking", na=False
    )
    work["defensive_duels"] = work["duels"] & work["sub_event_name_lower"].str.contains(
        "defending", na=False
    )
    work["duels_won"] = work["duels"] & work["tag_ids"].map(lambda tags: TAG_DUEL_WON in tags)

    work["dribbles"] = work["sub_event_name_lower"].str.contains("dribble", na=False)
    work["successful_dribbles"] = work["dribbles"] & (
        work["tag_ids"].map(lambda tags: TAG_ACCURATE in tags or TAG_DUEL_WON in tags)
    )

    # Wyscout public data does not expose a clean "tackle" event in every file.
    # A won ground defending duel is the closest transparent proxy for this first table.
    work["tackles"] = work["defensive_duels"] & work["duels_won"]
    work["interceptions"] = work["sub_event_name_lower"].str.contains(
        "interception", na=False
    ) | work["tag_ids"].map(lambda tags: TAG_INTERCEPTION in tags)
    work["clearances"] = work["sub_event_name_lower"].str.contains(
        "clearance", na=False
    ) | work["tag_ids"].map(lambda tags: TAG_CLEARANCE in tags)
    work["recoveries"] = (
        work["event_name_lower"].str.contains("recovery", na=False)
        | work["sub_event_name_lower"].str.contains("recovery", na=False)
    )
    work["fouls_committed"] = work["event_name_lower"].eq("foul")

    for column in WYSCOUT_ACTION_COLUMNS:
        work[column] = work[column].astype(int)

    counts = work.groupby("player_id", as_index=False).agg(
        appearances=("match_id", "nunique"),
        primary_team_id=("team_id", most_frequent_non_missing),
        **{column: (column, "sum") for column in WYSCOUT_ACTION_COLUMNS},
    )
    return counts.sort_values("player_id")


def count_player_events_by_group(
    events: pd.DataFrame, group_columns: list[str]
) -> pd.DataFrame:
    required_group_columns = [
        column
        for column in group_columns
        if column not in {"player_id", "team_id", "match_id"}
    ]
    _require_columns(
        events,
        ["eventName", "subEventName", "playerId", "matchId", "teamId", "tags"]
        + required_group_columns,
        "Wyscout events",
    )

    work = _prepare_event_count_work(events)
    if work.empty:
        return pd.DataFrame(columns=group_columns + ["appearances"] + WYSCOUT_ACTION_COLUMNS)

    counts = work.groupby(group_columns, as_index=False).agg(
        appearances=("match_id", "nunique"),
        **{column: (column, "sum") for column in WYSCOUT_ACTION_COLUMNS},
    )
    return counts.sort_values(group_columns)


def _prepare_event_count_work(events: pd.DataFrame) -> pd.DataFrame:
    work = events.copy()
    work = work[pd.to_numeric(work["playerId"], errors="coerce").fillna(0).astype(int) > 0]
    if work.empty:
        return work

    work["player_id"] = pd.to_numeric(work["playerId"], errors="raise").astype(int)
    work["match_id"] = pd.to_numeric(work["matchId"], errors="raise").astype(int)
    work["team_id"] = pd.to_numeric(work["teamId"], errors="coerce").astype("Int64")
    work["event_name_lower"] = work["eventName"].fillna("").astype(str).str.lower()
    work["sub_event_name_lower"] = work["subEventName"].fillna("").astype(str).str.lower()
    work["tag_ids"] = work["tags"].map(extract_tag_ids)

    work["passes"] = work["event_name_lower"].eq("pass")
    work["accurate_passes"] = work["passes"] & work["tag_ids"].map(
        lambda tags: TAG_ACCURATE in tags
    )
    work["key_passes"] = work["tag_ids"].map(lambda tags: TAG_KEY_PASS in tags)
    work["assists"] = work["tag_ids"].map(lambda tags: TAG_ASSIST in tags)
    work["crosses"] = work["sub_event_name_lower"].str.contains("cross", na=False)
    work["long_passes"] = work["passes"] & (
        work["sub_event_name_lower"].str.contains("long", na=False)
        | work["sub_event_name_lower"].eq("launch")
    )

    work["shots"] = work["event_name_lower"].eq("shot")
    work["goals"] = work["shots"] & work["tag_ids"].map(lambda tags: TAG_GOAL in tags)

    work["duels"] = work["event_name_lower"].eq("duel")
    work["offensive_duels"] = work["duels"] & work["sub_event_name_lower"].str.contains(
        "attacking", na=False
    )
    work["defensive_duels"] = work["duels"] & work["sub_event_name_lower"].str.contains(
        "defending", na=False
    )
    work["duels_won"] = work["duels"] & work["tag_ids"].map(lambda tags: TAG_DUEL_WON in tags)

    work["dribbles"] = work["sub_event_name_lower"].str.contains("dribble", na=False)
    work["successful_dribbles"] = work["dribbles"] & (
        work["tag_ids"].map(lambda tags: TAG_ACCURATE in tags or TAG_DUEL_WON in tags)
    )

    work["tackles"] = work["defensive_duels"] & work["duels_won"]
    work["interceptions"] = work["sub_event_name_lower"].str.contains(
        "interception", na=False
    ) | work["tag_ids"].map(lambda tags: TAG_INTERCEPTION in tags)
    work["clearances"] = work["sub_event_name_lower"].str.contains(
        "clearance", na=False
    ) | work["tag_ids"].map(lambda tags: TAG_CLEARANCE in tags)
    work["recoveries"] = (
        work["event_name_lower"].str.contains("recovery", na=False)
        | work["sub_event_name_lower"].str.contains("recovery", na=False)
    )
    work["fouls_committed"] = work["event_name_lower"].eq("foul")

    for column in WYSCOUT_ACTION_COLUMNS:
        work[column] = work[column].astype(int)

    return work


def extract_tag_ids(value: object) -> set[int]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return set()

    if not isinstance(value, list):
        return set()

    tag_ids = set()
    for item in value:
        if isinstance(item, dict) and "id" in item:
            tag_ids.add(int(item["id"]))
        elif isinstance(item, int):
            tag_ids.add(item)
    return tag_ids


def estimate_player_minutes(matches: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    if matches.empty:
        return pd.DataFrame(columns=["player_id", "minutes", "minute_appearances"])

    if "teamsData" not in matches.columns:
        return pd.DataFrame(columns=["player_id", "minutes", "minute_appearances"])

    _require_columns(events, ["matchId", "matchPeriod", "eventSec"], "Wyscout events")
    rows = []

    for _, match in matches.iterrows():
        match_id = int(match["wyId"])
        match_events = events[events["matchId"] == match_id]
        match_end_minute = calculate_match_end_minute(match_events)
        teams_data = _ensure_dict(match.get("teamsData"))
        if not teams_data:
            continue

        player_rows = _minutes_for_match(match_id, teams_data, match_end_minute)
        rows.extend(player_rows)

    if not rows:
        return pd.DataFrame(columns=["player_id", "minutes", "minute_appearances"])

    player_match_minutes = pd.DataFrame(rows)
    player_match_minutes["minutes"] = (
        player_match_minutes["end_minute"] - player_match_minutes["start_minute"]
    ).clip(lower=0)
    player_match_minutes = player_match_minutes[player_match_minutes["minutes"] > 0]

    return player_match_minutes.groupby("player_id", as_index=False).agg(
        minutes=("minutes", "sum"),
        minute_appearances=("match_id", "nunique"),
    )


def estimate_player_minutes_by_team(
    matches: pd.DataFrame, events: pd.DataFrame, competition: str
) -> pd.DataFrame:
    if matches.empty or "teamsData" not in matches.columns:
        return pd.DataFrame(
            columns=["competition", "player_id", "team_id", "minutes", "minute_appearances"]
        )

    _require_columns(events, ["matchId", "matchPeriod", "eventSec"], "Wyscout events")
    rows = []

    for _, match in matches.iterrows():
        match_id = int(match["wyId"])
        match_events = events[events["matchId"] == match_id]
        match_end_minute = calculate_match_end_minute(match_events)
        teams_data = _ensure_dict(match.get("teamsData"))
        if not teams_data:
            continue

        player_rows = _minutes_for_match(match_id, teams_data, match_end_minute)
        for row in player_rows:
            row["competition"] = competition
        rows.extend(player_rows)

    if not rows:
        return pd.DataFrame(
            columns=["competition", "player_id", "team_id", "minutes", "minute_appearances"]
        )

    player_match_minutes = pd.DataFrame(rows)
    player_match_minutes["minutes"] = (
        player_match_minutes["end_minute"] - player_match_minutes["start_minute"]
    ).clip(lower=0)
    player_match_minutes = player_match_minutes[player_match_minutes["minutes"] > 0]

    return player_match_minutes.groupby(
        ["competition", "player_id", "team_id"], as_index=False
    ).agg(
        minutes=("minutes", "sum"),
        minute_appearances=("match_id", "nunique"),
    )


def calculate_match_end_minute(match_events: pd.DataFrame) -> float:
    if match_events.empty or "eventSec" not in match_events.columns:
        return 90.0

    period_order = ["1H", "2H", "E1", "E2"]
    total = 0.0
    for period in period_order:
        period_events = match_events[match_events["matchPeriod"] == period]
        if not period_events.empty:
            total += float(pd.to_numeric(period_events["eventSec"], errors="coerce").max()) / 60.0

    if total == 0.0:
        total = float(pd.to_numeric(match_events["eventSec"], errors="coerce").max()) / 60.0

    if {"1H", "2H"}.issubset(set(match_events["matchPeriod"].dropna().astype(str))):
        total = max(total, 90.0)
    return round(total, 2)


def build_player_features(
    event_counts: pd.DataFrame,
    player_metadata: pd.DataFrame,
    minutes: pd.DataFrame | None,
    reference_date: date | None,
) -> tuple[pd.DataFrame, str]:
    _require_columns(player_metadata, ["wyId", "shortName"], "Wyscout player metadata")

    features = event_counts.merge(
        player_metadata,
        left_on="player_id",
        right_on="wyId",
        how="left",
    )

    features["fullName"] = features.apply(_full_name, axis=1)
    if reference_date is not None and "birthDate" in features.columns:
        features["age_at_competition_midpoint"] = features["birthDate"].map(
            lambda value: calculate_age(value, reference_date)
        )

    normalization = "per_match"
    if minutes is not None and not minutes.empty:
        features = features.merge(minutes, on="player_id", how="left")
        coverage = features["minutes"].notna().mean()
        if coverage >= 0.95:
            normalization = "per90"
            features["minutes"] = features["minutes"].fillna(0)
            for column in WYSCOUT_ACTION_COLUMNS:
                features[f"{column}_per90"] = np.where(
                    features["minutes"] > 0,
                    features[column] / features["minutes"] * 90.0,
                    0.0,
                )

    if normalization == "per_match":
        if "minutes" not in features.columns:
            features["minutes"] = pd.NA
        for column in WYSCOUT_ACTION_COLUMNS:
            features[f"{column}_per_match"] = np.where(
                features["appearances"] > 0,
                features[column] / features["appearances"],
                0.0,
            )

    features["feature_normalization"] = normalization
    return _order_feature_columns(features, normalization), normalization


def most_frequent_non_missing(series: pd.Series) -> object:
    non_missing = series.dropna()
    if non_missing.empty:
        return pd.NA
    return non_missing.value_counts().index[0]


def calculate_reference_date(matches: pd.DataFrame) -> date | None:
    for column in ["dateutc", "date"]:
        if column in matches.columns:
            parsed = pd.to_datetime(matches[column], errors="coerce", utc=True)
            parsed = parsed.dropna()
            if not parsed.empty:
                midpoint = parsed.sort_values().iloc[len(parsed) // 2]
                return midpoint.date()
    return None


def calculate_age(birth_date: object, reference_date: date) -> float | pd._libs.missing.NAType:
    if pd.isna(birth_date):
        return pd.NA
    parsed = pd.to_datetime(birth_date, errors="coerce")
    if pd.isna(parsed):
        return pd.NA
    born = parsed.date()
    age = reference_date.year - born.year
    if (reference_date.month, reference_date.day) < (born.month, born.day):
        age -= 1
    return float(age)


def _minutes_for_match(
    match_id: int, teams_data: dict, match_end_minute: float
) -> list[dict[str, object]]:
    entries = {}

    for team_key, team_data in teams_data.items():
        team_id = int(team_data.get("teamId", team_key))
        formation = team_data.get("formation", {}) if isinstance(team_data, dict) else {}
        lineup = _ensure_list(formation.get("lineup", []))
        substitutions = _ensure_list(formation.get("substitutions", []))

        for player in lineup:
            player_id = _player_id_from_entry(player)
            if player_id is None:
                continue
            entries[(match_id, player_id)] = {
                "match_id": match_id,
                "team_id": team_id,
                "player_id": player_id,
                "start_minute": 0.0,
                "end_minute": match_end_minute,
            }

        substitutions = [
            substitution
            for substitution in substitutions
            if isinstance(substitution, dict)
        ]
        for substitution in sorted(substitutions, key=lambda item: item.get("minute", 0)):
            minute = float(substitution.get("minute", 0))
            player_out = _safe_int(substitution.get("playerOut"))
            player_in = _safe_int(substitution.get("playerIn"))

            if player_out is not None and (match_id, player_out) in entries:
                entries[(match_id, player_out)]["end_minute"] = min(
                    entries[(match_id, player_out)]["end_minute"], minute
                )

            if player_in is not None:
                entries[(match_id, player_in)] = {
                    "match_id": match_id,
                    "team_id": team_id,
                    "player_id": player_in,
                    "start_minute": minute,
                    "end_minute": match_end_minute,
                }

    return list(entries.values())


def _player_id_from_entry(player: object) -> int | None:
    if isinstance(player, dict):
        for key in ["playerId", "wyId", "id"]:
            if key in player:
                return _safe_int(player[key])
    return _safe_int(player)


def _safe_int(value: object) -> int | None:
    if value is None or pd.isna(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ensure_dict(value: object) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _ensure_list(value: object) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        if value.strip().lower() in {"", "null", "none"}:
            return []
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _full_name(row: pd.Series) -> str:
    if "fullName" in row and not pd.isna(row["fullName"]):
        return str(row["fullName"])
    parts = [row.get("firstName"), row.get("middleName"), row.get("lastName")]
    full_name = " ".join(
        str(part).strip() for part in parts if not pd.isna(part) and str(part).strip()
    )
    if full_name:
        return full_name
    return row.get("shortName")


def _order_feature_columns(features: pd.DataFrame, normalization: str) -> pd.DataFrame:
    metadata_columns = [
        "player_id",
        "wyId",
        "shortName",
        "fullName",
        "firstName",
        "middleName",
        "lastName",
        "role_name",
        "foot",
        "height",
        "weight",
        "birthDate",
        "age_at_competition_midpoint",
        "birthArea_name",
        "passportArea_name",
        "currentTeamId",
        "currentNationalTeamId",
        "primary_team_id",
        "appearances",
        "minutes",
        "feature_normalization",
    ]
    normalized_columns = [
        f"{column}_{normalization}" for column in WYSCOUT_ACTION_COLUMNS
    ]
    ordered = [
        column
        for column in metadata_columns + WYSCOUT_ACTION_COLUMNS + normalized_columns
        if column in features.columns
    ]
    remaining = [column for column in features.columns if column not in ordered]
    return features[ordered + remaining].sort_values(["appearances", "shortName"], ascending=[False, True])


def _require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
