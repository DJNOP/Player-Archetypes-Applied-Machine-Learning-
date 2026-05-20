import json
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR


try:
    from statsbombpy import sb
except ImportError as exc:
    raise ImportError(
        "statsbombpy is required. Install dependencies with: pip install -r requirements.txt"
    ) from exc


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_competitions(use_cache: bool = True) -> pd.DataFrame:
    path = RAW_DATA_DIR / "competitions.csv"
    if use_cache and path.exists():
        competitions = pd.read_csv(path)
    else:
        competitions = sb.competitions()
        _ensure_parent_dir(path)
        competitions.to_csv(path, index=False)

    _require_columns(
        competitions,
        ["competition_id", "season_id", "competition_name", "season_name"],
        "competitions",
    )
    return competitions


def find_competition_season(
    competitions: pd.DataFrame, competition_name: str, season_name: str
) -> tuple[int, int]:
    matches = competitions[
        (competitions["competition_name"] == competition_name)
        & (competitions["season_name"].astype(str) == str(season_name))
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one competition-season for {competition_name} {season_name}, "
            f"found {len(matches)}."
        )

    row = matches.iloc[0]
    return int(row["competition_id"]), int(row["season_id"])


def load_matches(
    competition_id: int, season_id: int, use_cache: bool = True
) -> pd.DataFrame:
    path = RAW_DATA_DIR / f"matches_competition_{competition_id}_season_{season_id}.csv"
    if use_cache and path.exists():
        matches = pd.read_csv(path)
    else:
        matches = sb.matches(competition_id=competition_id, season_id=season_id)
        _ensure_parent_dir(path)
        matches.to_csv(path, index=False)

    _require_columns(matches, ["match_id", "match_date", "home_team", "away_team"], "matches")
    return matches


def load_events(match_id: int, use_cache: bool = True) -> pd.DataFrame:
    path = RAW_DATA_DIR / "events" / f"match_{match_id}.json"
    if use_cache and path.exists():
        with path.open("r", encoding="utf-8") as file:
            events = pd.DataFrame(json.load(file))
    else:
        events = sb.events(match_id=match_id)
        _ensure_parent_dir(path)
        events.to_json(path, orient="records", indent=2, force_ascii=False)

    _require_columns(
        events,
        ["match_id", "type", "team", "player_id", "player", "minute", "second"],
        f"events for match {match_id}",
    )
    return events


def load_lineups(match_id: int, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    path = RAW_DATA_DIR / "lineups" / f"match_{match_id}.json"
    if use_cache and path.exists():
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        lineups = {team: pd.DataFrame(rows) for team, rows in payload.items()}
    else:
        lineups = sb.lineups(match_id=match_id)
        payload = {
            team: lineup.to_dict(orient="records") for team, lineup in lineups.items()
        }
        _ensure_parent_dir(path)
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

    if not lineups:
        raise ValueError(f"No lineups found for match {match_id}.")

    for team, lineup in lineups.items():
        _require_columns(
            lineup,
            ["player_id", "player_name", "country", "positions"],
            f"lineup for {team} in match {match_id}",
        )

    return lineups
