import json
import zipfile
from pathlib import Path

import pandas as pd

from src.config import WYSCOUT_EXTERNAL_DIR
from src.metadata_sources import load_wyscout_player_metadata


COMPETITION_ALIASES = {
    "england": "England",
    "premier_league": "England",
    "world cup": "World_Cup",
    "world_cup": "World_Cup",
    "worldcup": "World_Cup",
    "france": "France",
    "germany": "Germany",
    "italy": "Italy",
    "spain": "Spain",
    "euro": "European_Championship",
    "european_championship": "European_Championship",
}


def list_available_competitions(root: Path = WYSCOUT_EXTERNAL_DIR) -> list[str]:
    competitions = set()
    for feed in ["events", "matches"]:
        competitions.update(_competitions_for_feed(root, feed))
    return sorted(competitions)


def choose_default_competition(root: Path = WYSCOUT_EXTERNAL_DIR) -> str:
    competitions = list_available_competitions(root)
    if not competitions:
        raise FileNotFoundError(
            f"No Wyscout competition files found under {root}. "
            "Run python scripts/00_download_wyscout_public.py first."
        )

    if "England" in competitions:
        return "England"
    if "World_Cup" in competitions:
        return "World_Cup"
    return competitions[0]


def print_available_competitions(root: Path = WYSCOUT_EXTERNAL_DIR) -> None:
    competitions = list_available_competitions(root)
    if not competitions:
        print(f"No Wyscout competition files found under {root}.")
        return

    print("Available Wyscout competitions:")
    for competition in competitions:
        print(f"- {competition}")


def load_players(root: Path = WYSCOUT_EXTERNAL_DIR) -> pd.DataFrame:
    path = Path(root) / "players.json"
    _require_file(path, "Wyscout players JSON")
    return _records_to_frame(_load_json_path(path), "players")


def load_player_metadata(root: Path = WYSCOUT_EXTERNAL_DIR) -> pd.DataFrame:
    path = Path(root) / "players.json"
    return load_wyscout_player_metadata(path)


def load_teams(root: Path = WYSCOUT_EXTERNAL_DIR) -> pd.DataFrame:
    path = Path(root) / "teams.json"
    _require_file(path, "Wyscout teams JSON")
    return _records_to_frame(_load_json_path(path), "teams")


def load_matches(competition: str, root: Path = WYSCOUT_EXTERNAL_DIR) -> pd.DataFrame:
    competition = normalize_competition_name(competition)
    payload = _load_competition_json(root, "matches", competition)
    matches = _records_to_frame(payload, "matches")
    if "wyId" not in matches.columns:
        raise ValueError(f"Wyscout matches for {competition} are missing 'wyId'.")
    return matches


def load_events(competition: str, root: Path = WYSCOUT_EXTERNAL_DIR) -> pd.DataFrame:
    competition = normalize_competition_name(competition)
    payload = _load_competition_json(root, "events", competition)
    events = _records_to_frame(payload, "events")
    required = ["eventName", "playerId", "matchId"]
    missing = [column for column in required if column not in events.columns]
    if missing:
        raise ValueError(f"Wyscout events for {competition} are missing columns: {missing}")
    return events


def normalize_competition_name(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_")
    return COMPETITION_ALIASES.get(key, str(name).strip())


def _competitions_for_feed(root: Path, feed: str) -> set[str]:
    root = Path(root)
    competitions = set()

    extracted_dir = root / feed
    if extracted_dir.exists():
        for path in extracted_dir.rglob(f"{feed}_*.json"):
            competitions.add(_competition_from_filename(path.name, feed))

    zip_path = root / f"{feed}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as archive:
            for name in archive.namelist():
                filename = Path(name).name
                if filename.startswith(f"{feed}_") and filename.endswith(".json"):
                    competitions.add(_competition_from_filename(filename, feed))

    return {competition for competition in competitions if competition}


def _competition_from_filename(filename: str, feed: str) -> str:
    prefix = f"{feed}_"
    if not filename.startswith(prefix) or not filename.endswith(".json"):
        return ""
    return filename[len(prefix) : -len(".json")]


def _load_competition_json(root: Path, feed: str, competition: str) -> object:
    root = Path(root)
    filename = f"{feed}_{competition}.json"

    extracted_candidates = [
        root / feed / filename,
        root / filename,
    ]
    for path in extracted_candidates:
        if path.exists():
            return _load_json_path(path)

    zip_path = root / f"{feed}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as archive:
            member_name = _find_zip_member(archive, filename)
            if member_name is None:
                available = sorted(_competitions_for_feed(root, feed))
                raise FileNotFoundError(
                    f"Could not find {filename} inside {zip_path}. "
                    f"Available competitions: {available}"
                )
            with archive.open(member_name) as file:
                return json.load(file)

    raise FileNotFoundError(
        f"Missing Wyscout {feed} file for competition '{competition}'. "
        f"Expected {root / feed / filename} or {zip_path}. "
        "Run python scripts/00_download_wyscout_public.py first."
    )


def _find_zip_member(archive: zipfile.ZipFile, filename: str) -> str | None:
    for member_name in archive.namelist():
        if Path(member_name).name == filename:
            return member_name
    return None


def _load_json_path(path: Path) -> object:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _records_to_frame(payload: object, name: str) -> pd.DataFrame:
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = payload.get(name)
        if rows is None:
            raise ValueError(f"Expected list JSON or dictionary with '{name}' key.")
    else:
        raise ValueError(f"Expected Wyscout {name} JSON to be a list or dictionary.")

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"Wyscout {name} data is empty.")
    return frame


def _require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {description}: {path}. "
            "Run python scripts/00_download_wyscout_public.py first."
        )

