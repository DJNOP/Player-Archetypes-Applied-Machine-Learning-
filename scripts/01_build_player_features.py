import argparse
import os
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    COMPETITION_NAME,
    DEFAULT_MAX_MATCHES,
    PLAYER_FEATURES_PATH,
    PLAYER_MATCH_FEATURES_PATH,
    PROCESSED_DATA_DIR,
    SEASON_NAME,
)
from src.data_loading import (  # noqa: E402
    find_competition_season,
    load_competitions,
    load_events,
    load_lineups,
    load_matches,
)
from src.features import aggregate_player_features, build_player_match_features  # noqa: E402
from src.validation import validate_player_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Phase 1 player features from StatsBomb Open Data."
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=int(os.getenv("MAX_MATCHES", DEFAULT_MAX_MATCHES)),
        help="Number of matches to process. Defaults to a small sample.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Ignore cached raw files and download again.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_matches <= 0:
        raise ValueError("--max-matches must be positive.")

    use_cache = not args.force_download
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    competitions = load_competitions(use_cache=use_cache)
    competition_id, season_id = find_competition_season(
        competitions, COMPETITION_NAME, SEASON_NAME
    )

    matches = load_matches(competition_id, season_id, use_cache=use_cache)
    matches = (
        matches.sort_values(["match_date", "match_id"])
        .head(args.max_matches)
        .reset_index(drop=True)
    )
    if matches.empty:
        raise ValueError("No matches selected for processing.")

    player_match_frames = []
    for _, match_row in matches.iterrows():
        match_id = int(match_row["match_id"])
        print(
            f"Processing match {match_id}: {match_row['home_team']} vs {match_row['away_team']}"
        )
        events = load_events(match_id, use_cache=use_cache)
        lineups = load_lineups(match_id, use_cache=use_cache)
        player_match_frames.append(build_player_match_features(events, lineups, match_row))

    player_match_features = pd.concat(player_match_frames, ignore_index=True)
    player_features = aggregate_player_features(player_match_features)

    player_match_features.to_csv(PLAYER_MATCH_FEATURES_PATH, index=False)
    player_features.to_csv(PLAYER_FEATURES_PATH, index=False)

    validated = validate_player_features(PLAYER_FEATURES_PATH)

    print("\nPhase 1 complete.")
    print(f"Matches processed: {len(matches)}")
    print(f"Player-match rows: {len(player_match_features)}")
    print(f"Player rows: {len(validated)}")
    print(f"Wrote: {PLAYER_MATCH_FEATURES_PATH}")
    print(f"Wrote: {PLAYER_FEATURES_PATH}")


if __name__ == "__main__":
    main()

