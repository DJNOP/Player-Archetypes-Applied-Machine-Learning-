from __future__ import annotations

import re
import unicodedata
from typing import Mapping

import pandas as pd


COMPETITION_DISPLAY = {
    "England": "Premier League",
    "Spain": "La Liga",
    "Germany": "Bundesliga",
    "Italy": "Serie A",
    "France": "Ligue 1",
    "European_Championship": "UEFA Euro",
    "European Championship": "UEFA Euro",
    "World_Cup": "World Cup",
    "World Cup": "World Cup",
}

COMPETITION_SEASON = {
    "England": "2017/18",
    "Spain": "2017/18",
    "Germany": "2017/18",
    "Italy": "2017/18",
    "France": "2017/18",
    "European_Championship": "2016",
    "European Championship": "2016",
    "World_Cup": "2018",
    "World Cup": "2018",
}


def decode_escaped_unicode(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    if "\\u" not in text and "\\x" not in text:
        return text
    try:
        return text.encode("utf-8").decode("unicode_escape")
    except UnicodeDecodeError:
        return text


def normalize_name(value: object) -> str:
    text = decode_escaped_unicode(value).lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def competition_label(competition: object) -> str:
    text = decode_escaped_unicode(competition)
    return COMPETITION_DISPLAY.get(text, text.replace("_", " "))


def season_label(row_or_competition: Mapping[str, object] | pd.Series | object) -> str:
    if isinstance(row_or_competition, (dict, pd.Series)):
        for key in ["season", "season_name", "season_label"]:
            value = row_or_competition.get(key)
            if value is not None and not pd.isna(value) and str(value).strip():
                return decode_escaped_unicode(value)
        competition = row_or_competition.get("competition", row_or_competition.get("competition_name", ""))
    else:
        competition = row_or_competition
    competition = decode_escaped_unicode(competition)
    return COMPETITION_SEASON.get(competition, "")


def player_name(row: Mapping[str, object] | pd.Series) -> str:
    for key in ["shortName", "player_name", "player", "fullName"]:
        value = row.get(key)
        if value is not None and not pd.isna(value) and str(value).strip():
            return decode_escaped_unicode(value)
    return "Unknown player"


def team_name(row: Mapping[str, object] | pd.Series) -> str:
    for key in ["team_name", "team", "team_official_name", "club_name"]:
        value = row.get(key)
        if value is not None and not pd.isna(value) and str(value).strip():
            return decode_escaped_unicode(value)
    return "Unknown team"


def player_snapshot_label(row: Mapping[str, object] | pd.Series, prefer_full_name: bool = False) -> str:
    name = decode_escaped_unicode(row.get("fullName")) if prefer_full_name and row.get("fullName") is not None else player_name(row)
    team = team_name(row)
    season = season_label(row)
    if season:
        return f"{name} ({team}, {season})"
    competition = competition_label(row.get("competition", row.get("competition_name", "")))
    return f"{name} ({team}, {competition})"


def team_snapshot_label(row: Mapping[str, object] | pd.Series) -> str:
    team = team_name(row)
    competition = competition_label(row.get("competition", row.get("competition_name", "")))
    season = season_label(row)
    suffix = " ".join(part for part in [competition, season] if part)
    return f"{team} ({suffix})" if suffix else team


def add_player_snapshot_labels(df: pd.DataFrame, prefer_full_name: bool = False) -> pd.DataFrame:
    result = df.copy()
    result["player_snapshot_label"] = [player_snapshot_label(row, prefer_full_name=prefer_full_name) for _, row in result.iterrows()]
    result["season_label"] = [season_label(row) for _, row in result.iterrows()]
    result["competition_label"] = [competition_label(row.get("competition", row.get("competition_name", ""))) for _, row in result.iterrows()]
    result["team_name_clean"] = [team_name(row) for _, row in result.iterrows()]
    return result


def add_team_snapshot_labels(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["team_name_clean"] = [team_name(row) for _, row in result.iterrows()]
    result["team_snapshot_label"] = [team_snapshot_label(row) for _, row in result.iterrows()]
    result["season_label"] = [season_label(row) for _, row in result.iterrows()]
    result["competition_label"] = [competition_label(row.get("competition", row.get("competition_name", ""))) for _, row in result.iterrows()]
    return result

