from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd


HIGH_LEVEL_ARCHETYPE_GROUPS: dict[str, list[str]] = {
    "creative_attacker": [
        "Creative shooting forward",
        "Creative inside forward",
        "High-pressure shooting forward",
    ],
    "ball_winning_midfielder": [
        "Ball-winning holding midfielder",
        "Combative box-to-box midfielder",
        "Defensive possession midfielder",
    ],
    "possession_progressor": [
        "High-volume possession progressor",
        "Defensive possession midfielder",
        "Possession fullback",
        "Secure possession centre back",
    ],
    "centre_back": [
        "Secure possession centre back",
        "Long-ball aerial stopper",
    ],
    "fullback": [
        "Ball-winning wide defender",
        "Conservative long-ball fullback",
        "Possession fullback",
        "Crossing chance-creation fullback",
    ],
    "wide_creator": [
        "Duel-heavy wide forward",
        "Creative inside forward",
        "Wide crossing midfielder",
        "Crossing chance-creation fullback",
    ],
    "striker_finisher": [
        "Duel-heavy target striker",
        "Shot-heavy central finisher",
        "Creative shooting forward",
        "High-pressure shooting forward",
    ],
}


OUTCOME_OR_LEAKAGE_TOKENS = [
    "points",
    "rank",
    "win",
    "draw",
    "loss",
    "goal",
    "goals",
    "against",
    "difference",
    "champion",
    "top_4",
    "match",
    "matches",
]


def build_team_archetype_composition(
    labeled_players: pd.DataFrame,
    team_success: pd.DataFrame | None = None,
) -> pd.DataFrame:
    validate_labeled_player_input(labeled_players)
    rows = []
    labels = sorted(labeled_players["final_manual_label"].dropna().unique())
    role_groups = ["attacker", "midfielder", "defender"]

    for (competition, team_id), group in labeled_players.groupby(["competition", "team_id"]):
        total_players = len(group)
        total_minutes = float(pd.to_numeric(group["minutes"], errors="coerce").fillna(0).sum())
        row: dict[str, object] = {
            "competition": competition,
            "team_id": int(team_id),
            "team_name": mode_value(group, "team_name"),
            "players_with_archetype": int(total_players),
            "total_archetype_minutes": total_minutes,
            "players_450_plus": int((pd.to_numeric(group["minutes"], errors="coerce").fillna(0) >= 450).sum()),
            "players_900_plus": int((pd.to_numeric(group["minutes"], errors="coerce").fillna(0) >= 900).sum()),
            "top_11_minutes_share": top_n_minutes_share(group, 11),
            "top_15_minutes_share": top_n_minutes_share(group, 15),
        }

        minute_shares = {}
        for label in labels:
            safe = safe_feature_name(label)
            mask = group["final_manual_label"] == label
            count = int(mask.sum())
            minutes = float(pd.to_numeric(group.loc[mask, "minutes"], errors="coerce").fillna(0).sum())
            share = safe_divide(count, total_players)
            minute_share = safe_divide(minutes, total_minutes)
            row[f"count_{safe}"] = count
            row[f"share_{safe}"] = share
            row[f"minutes_share_{safe}"] = minute_share
            minute_shares[label] = minute_share

        for role_group in role_groups:
            safe = safe_feature_name(role_group)
            mask = group["macro_role_group"].fillna("").astype(str).str.lower() == role_group
            count = int(mask.sum())
            minutes = float(pd.to_numeric(group.loc[mask, "minutes"], errors="coerce").fillna(0).sum())
            row[f"{safe}_player_count"] = count
            row[f"{safe}_minutes_share"] = safe_divide(minutes, total_minutes)

        row["archetype_diversity_shannon"] = shannon_entropy(list(minute_shares.values()))
        row.update(build_balance_features(minute_shares, row))
        rows.append(row)

    composition = pd.DataFrame(rows).sort_values(["competition", "team_name"]).reset_index(drop=True)
    if team_success is not None:
        success_cols = [
            "competition",
            "team_id",
            "matches_played",
            "wins",
            "draws",
            "losses",
            "goals_for",
            "goals_against",
            "goal_difference",
            "points",
            "points_per_match",
            "goal_difference_per_match",
            "goals_for_per_match",
            "goals_against_per_match",
            "rank_in_competition",
            "rank_percentile",
            "top_4_or_equivalent",
            "champion",
            "tournament_mode",
        ]
        available = [column for column in success_cols if column in team_success.columns]
        composition = composition.merge(
            team_success[available],
            on=["competition", "team_id"],
            how="left",
            validate="one_to_one",
        )
    validate_team_composition(composition)
    return composition


def build_balance_features(minute_shares: dict[str, float], base_row: dict[str, object]) -> dict[str, float]:
    features = {
        "defender_minutes_share": float(base_row.get("defender_minutes_share", 0.0)),
        "midfielder_minutes_share": float(base_row.get("midfielder_minutes_share", 0.0)),
        "attacker_minutes_share": float(base_row.get("attacker_minutes_share", 0.0)),
    }
    for group_name, labels in HIGH_LEVEL_ARCHETYPE_GROUPS.items():
        features[f"{group_name}_share"] = round(float(sum(minute_shares.get(label, 0.0) for label in labels)), 6)
    return features


def validate_labeled_player_input(df: pd.DataFrame) -> None:
    required = {"competition", "team_id", "team_name", "final_manual_label", "macro_role_group", "minutes"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Labeled player archetype input missing columns: {missing}")
    if df["final_manual_label"].isna().any():
        raise ValueError("Labeled player archetype input contains missing final_manual_label values.")
    forbidden = find_betting_columns(df.columns)
    if forbidden:
        raise ValueError(f"Betting/odds columns are not allowed: {forbidden}")


def validate_team_composition(df: pd.DataFrame) -> None:
    duplicates = int(df.duplicated(["competition", "team_id"]).sum())
    if duplicates:
        raise ValueError(f"Team composition has duplicated team-competition rows: {duplicates}")
    minute_share_columns = [column for column in df.columns if column.startswith("minutes_share_")]
    if minute_share_columns:
        totals = df[minute_share_columns].sum(axis=1)
        bad = ~np.isclose(totals, 1.0, atol=0.01)
        if bad.any():
            examples = df.loc[bad, ["competition", "team_id"]].head().to_dict("records")
            raise ValueError(f"Minute-weighted archetype shares do not sum to 1: {examples}")
    forbidden = find_betting_columns(df.columns)
    if forbidden:
        raise ValueError(f"Betting/odds columns are not allowed: {forbidden}")


def validate_domestic_success_matches(composition: pd.DataFrame) -> None:
    if "tournament_mode" not in composition.columns:
        raise ValueError("Composition table has not been merged with team success.")
    domestic = composition[composition["tournament_mode"] == False]  # noqa: E712
    missing = domestic["points_per_match"].isna().sum()
    if missing:
        raise ValueError(f"{missing} domestic team-composition rows are missing team success rows.")


def select_model_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded_exact = {
        "competition",
        "team_id",
        "team_name",
        "tournament_mode",
        "top_4_or_equivalent",
        "champion",
    }
    features = []
    for column in df.columns:
        lower = column.lower()
        if column in excluded_exact:
            continue
        if any(token in lower for token in OUTCOME_OR_LEAKAGE_TOKENS):
            continue
        if column.startswith(("count_", "share_", "minutes_share_")) or column.endswith(("_share", "_count")) or column in {
            "players_with_archetype",
            "total_archetype_minutes",
            "players_450_plus",
            "players_900_plus",
            "top_11_minutes_share",
            "top_15_minutes_share",
            "archetype_diversity_shannon",
        }:
            values = pd.to_numeric(df[column], errors="coerce")
            if values.notna().any() and values.nunique(dropna=True) > 1:
                features.append(column)
    forbidden = find_betting_columns(features)
    if forbidden:
        raise ValueError(f"Betting/odds columns are not allowed as model features: {forbidden}")
    return features


def build_team_composition_summary(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    domestic_rows = int((df["tournament_mode"] == False).sum()) if "tournament_mode" in df.columns else 0  # noqa: E712
    return pd.DataFrame(
        [
            {"metric": "team_composition_rows", "value": len(df), "notes": "All team-competition rows with archetypes"},
            {"metric": "domestic_rows_with_success", "value": domestic_rows, "notes": "Default modelling rows"},
            {"metric": "feature_columns", "value": len(feature_columns), "notes": "Candidate composition model features"},
            {"metric": "manual_label_count", "value": df.filter(like="minutes_share_").shape[1], "notes": "Minute-share archetype columns"},
            {"metric": "betting_odds_used", "value": "no", "notes": "No betting or gambling data used"},
        ]
    )


def build_feature_column_table(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    rows = []
    for column in feature_columns:
        if column.startswith("count_"):
            group = "archetype_count"
        elif column.startswith("share_"):
            group = "archetype_player_share"
        elif column.startswith("minutes_share_"):
            group = "archetype_minutes_share"
        elif column.endswith("_minutes_share"):
            group = "role_minutes_share"
        elif column.endswith("_share"):
            group = "balance_share"
        elif column.endswith("_count"):
            group = "role_count"
        else:
            group = "squad_structure"
        rows.append(
            {
                "feature": column,
                "feature_group": group,
                "missing_count": int(df[column].isna().sum()),
                "unique_values": int(df[column].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def find_betting_columns(columns: list[str] | pd.Index) -> list[str]:
    forbidden_tokens = ["bet", "odds", "bookmaker", "gambling", "wager"]
    return [column for column in columns if any(token in str(column).lower() for token in forbidden_tokens)]


def safe_feature_name(value: object) -> str:
    text = str(value).strip().lower()
    text = text.replace("/", "_")
    text = re.sub(r"[^0-9a-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(float(numerator) / float(denominator), 6)


def top_n_minutes_share(group: pd.DataFrame, n: int) -> float:
    minutes = pd.to_numeric(group["minutes"], errors="coerce").fillna(0).sort_values(ascending=False)
    total = float(minutes.sum())
    return safe_divide(float(minutes.head(n).sum()), total)


def shannon_entropy(shares: list[float]) -> float:
    entropy = 0.0
    for share in shares:
        if share > 0:
            entropy -= share * math.log(share)
    return round(entropy, 6)


def mode_value(df: pd.DataFrame, column: str) -> object:
    if column not in df.columns:
        return ""
    values = df[column].dropna()
    if values.empty:
        return ""
    return values.value_counts().index[0]
