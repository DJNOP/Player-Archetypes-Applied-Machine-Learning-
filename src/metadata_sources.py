import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from src.config import WYSCOUT_PLAYERS_PATH


WYSCOUT_PLAYER_COLUMNS = [
    "wyId",
    "shortName",
    "firstName",
    "middleName",
    "lastName",
    "birthDate",
    "foot",
    "height",
    "weight",
    "birthArea_name",
    "passportArea_name",
    "role_name",
    "currentTeamId",
    "currentNationalTeamId",
]


CANDIDATE_MATCH_COLUMNS = [
    "statsbomb_player_id",
    "statsbomb_player_name",
    "statsbomb_team",
    "wyscout_wyId",
    "wyscout_shortName",
    "wyscout_fullName",
    "wyscout_match_name",
    "match_score",
    "match_type",
    "high_confidence",
]


def load_wyscout_player_metadata(path: Path = WYSCOUT_PLAYERS_PATH) -> pd.DataFrame:
    """Load Wyscout player metadata from a local JSON file.

    The public Wyscout examples usually store a list of player dictionaries, but
    this also accepts a dictionary with a top-level "players" key.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Wyscout player metadata file not found: {path}. "
            "Place it at data/external/wyscout_players.json when available."
        )

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, dict):
        players = payload.get("players")
        if players is None:
            raise ValueError(
                "Expected Wyscout JSON to be a list or a dictionary with a 'players' key."
            )
    elif isinstance(payload, list):
        players = payload
    else:
        raise ValueError("Expected Wyscout JSON payload to be a list or dictionary.")

    rows = [_extract_wyscout_player_row(player) for player in players]
    metadata = pd.DataFrame(rows, columns=WYSCOUT_PLAYER_COLUMNS)

    if metadata.empty:
        raise ValueError(f"No Wyscout players found in {path}.")

    return metadata


def _extract_wyscout_player_row(player: dict) -> dict:
    if not isinstance(player, dict):
        raise ValueError("Each Wyscout player entry must be a dictionary.")

    return {
        "wyId": player.get("wyId"),
        "shortName": player.get("shortName"),
        "firstName": player.get("firstName"),
        "middleName": player.get("middleName"),
        "lastName": player.get("lastName"),
        "birthDate": player.get("birthDate"),
        "foot": player.get("foot"),
        "height": player.get("height"),
        "weight": player.get("weight"),
        "birthArea_name": _nested_name(player.get("birthArea")),
        "passportArea_name": _nested_name(player.get("passportArea")),
        "role_name": _nested_name(player.get("role")),
        "currentTeamId": player.get("currentTeamId"),
        "currentNationalTeamId": player.get("currentNationalTeamId"),
    }


def _nested_name(value: object) -> object:
    if isinstance(value, dict):
        return value.get("name")
    return pd.NA


def normalize_player_name(value: object) -> str:
    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_wyscout_full_name(row: pd.Series) -> str:
    parts = [row.get("firstName"), row.get("middleName"), row.get("lastName")]
    return " ".join(str(part).strip() for part in parts if not pd.isna(part) and str(part).strip())


def create_name_match_candidates(
    statsbomb_players: pd.DataFrame,
    wyscout_players: pd.DataFrame,
    score_threshold: float = 0.80,
    top_n: int = 3,
) -> pd.DataFrame:
    if statsbomb_players.empty or wyscout_players.empty:
        return pd.DataFrame(columns=CANDIDATE_MATCH_COLUMNS)

    required_statsbomb = ["player_id", "player_name"]
    required_wyscout = ["wyId", "shortName", "firstName", "middleName", "lastName"]
    _require_columns(statsbomb_players, required_statsbomb, "StatsBomb players")
    _require_columns(wyscout_players, required_wyscout, "Wyscout players")

    wyscout_candidates = []
    for _, row in wyscout_players.iterrows():
        full_name = build_wyscout_full_name(row)
        names = [row.get("shortName"), full_name]
        for raw_name in names:
            normalized = normalize_player_name(raw_name)
            if normalized:
                wyscout_candidates.append(
                    {
                        "wyId": row.get("wyId"),
                        "shortName": row.get("shortName"),
                        "fullName": full_name,
                        "match_name": raw_name,
                        "normalized_name": normalized,
                    }
                )

    rows = []
    statsbomb_unique = statsbomb_players.drop_duplicates("player_id").copy()
    for _, sb_row in statsbomb_unique.iterrows():
        sb_name = sb_row["player_name"]
        normalized_sb_name = normalize_player_name(sb_name)
        scored = []

        for wy_row in wyscout_candidates:
            score = SequenceMatcher(
                None, normalized_sb_name, wy_row["normalized_name"]
            ).ratio()
            if score >= score_threshold:
                scored.append((score, wy_row))

        scored = sorted(scored, key=lambda item: item[0], reverse=True)[:top_n]
        for score, wy_row in scored:
            match_type = "exact" if score == 1.0 else "fuzzy"
            rows.append(
                {
                    "statsbomb_player_id": sb_row["player_id"],
                    "statsbomb_player_name": sb_name,
                    "statsbomb_team": sb_row.get("team"),
                    "wyscout_wyId": wy_row["wyId"],
                    "wyscout_shortName": wy_row["shortName"],
                    "wyscout_fullName": wy_row["fullName"],
                    "wyscout_match_name": wy_row["match_name"],
                    "match_score": round(score, 4),
                    "match_type": match_type,
                    "high_confidence": bool(score >= 0.97),
                }
            )

    return pd.DataFrame(rows, columns=CANDIDATE_MATCH_COLUMNS).sort_values(
        ["statsbomb_player_name", "match_score"], ascending=[True, False]
    )


def _require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")

