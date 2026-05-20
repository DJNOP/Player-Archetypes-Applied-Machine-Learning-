from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.labeling_helpers import add_player_snapshot_labels, add_team_snapshot_labels, decode_escaped_unicode  # noqa: E402
from src.latest_outputs import LATEST_TABLES_DIR, append_latest_manifest, ensure_latest_dirs, manifest_row  # noqa: E402


PLAYER_SOURCE = PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv"
TEAM_COMPOSITION_SOURCE = PROJECT_ROOT / "data" / "processed" / "wyscout" / "team_archetype_composition_wyscout.csv"
PLAYER_OUT = LATEST_TABLES_DIR / "player_snapshot_label_registry.csv"
TEAM_OUT = LATEST_TABLES_DIR / "team_snapshot_label_registry.csv"


def main() -> None:
    ensure_latest_dirs()
    players = pd.read_csv(PLAYER_SOURCE)
    players = add_player_snapshot_labels(players, prefer_full_name=False)
    player_cols = [
        "row_key",
        "competition",
        "competition_label",
        "season_label",
        "player_id",
        "shortName",
        "fullName",
        "team_id",
        "team_name_clean",
        "role_group",
        "final_manual_label",
        "minutes",
        "player_snapshot_label",
    ]
    player_registry = players[[col for col in player_cols if col in players.columns]].copy()
    for col in ["shortName", "fullName", "final_manual_label"]:
        if col in player_registry.columns:
            player_registry[col] = player_registry[col].map(decode_escaped_unicode)
    player_registry.to_csv(PLAYER_OUT, index=False)

    teams = pd.read_csv(TEAM_COMPOSITION_SOURCE)
    teams = add_team_snapshot_labels(teams)
    team_cols = [
        "competition",
        "competition_label",
        "season_label",
        "team_id",
        "team_name_clean",
        "matches_played",
        "points_per_match",
        "rank_percentile",
        "team_snapshot_label",
    ]
    team_registry = teams[[col for col in team_cols if col in teams.columns]].copy()
    team_registry.to_csv(TEAM_OUT, index=False)

    append_latest_manifest(
        [
            manifest_row(
                PLAYER_SOURCE,
                PLAYER_OUT,
                "csv",
                "label_registry",
                "Use for snapshot-specific player labels in plots.",
                "A row is a player-team-competition snapshot, not a career identity.",
            ),
            manifest_row(
                TEAM_COMPOSITION_SOURCE,
                TEAM_OUT,
                "csv",
                "label_registry",
                "Use for team-season labels in plots.",
                "Domestic teams are treated as team-season snapshots.",
            ),
        ]
    )
    print(f"Snapshot label registries written: {len(player_registry)} player rows, {len(team_registry)} team rows.")


if __name__ == "__main__":
    main()

