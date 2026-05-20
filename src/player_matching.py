from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_SELECTED_PLAYER_COLUMNS = [
    "player",
    "team",
    "competition",
    "final_manual_label",
    "role_group",
    "minutes",
    "player_score_within_archetype",
    "key_strengths_features",
    "height",
    "weight",
    "foot",
    "age",
    "caveat",
]

CURRENT_PLAYER_TEMPLATE_BASE_COLUMNS = [
    "player",
    "team",
    "league",
    "season",
    "position",
    "age",
    "height",
    "weight",
    "foot",
    "minutes",
]

CURRENT_PLAYER_FEATURE_COLUMNS = [
    "passes_per90",
    "accurate_passes_per90",
    "key_passes_per90",
    "crosses_per90",
    "long_passes_per90",
    "shots_per90",
    "dribbles_per90",
    "successful_dribbles_per90",
    "offensive_duels_per90",
    "duels_per90",
    "defensive_duels_per90",
    "duels_won_per90",
    "tackles_per90",
    "interceptions_per90",
    "clearances_per90",
    "recoveries_per90",
    "pass_completion_rate",
    "dribble_success_rate",
    "duel_success_rate",
    "defensive_activity_p90",
    "ball_winning_p90",
    "creative_activity_p90",
    "crossing_intensity",
    "total_actions_per90",
    "shooting_intensity",
]

ARCHETYPE_FEATURES: dict[str, list[str]] = {
    "Duel-heavy wide forward": [
        "offensive_duels_per90",
        "dribbles_per90",
        "successful_dribbles_per90",
        "crosses_per90",
        "shots_per90",
    ],
    "High-pressure shooting forward": [
        "shots_per90",
        "shooting_intensity",
        "offensive_duels_per90",
        "defensive_activity_p90",
        "creative_activity_p90",
    ],
    "Duel-heavy target striker": [
        "offensive_duels_per90",
        "duels_won_per90",
        "duel_success_rate",
        "shots_per90",
        "total_actions_per90",
    ],
    "Shot-heavy central finisher": [
        "shots_per90",
        "shooting_intensity",
        "offensive_duels_per90",
        "total_actions_per90",
        "xg_per_shot",
    ],
    "Creative shooting forward": [
        "shots_per90",
        "key_passes_per90",
        "creative_activity_p90",
        "dribbles_per90",
        "offensive_duels_per90",
    ],
    "Creative inside forward": [
        "key_passes_per90",
        "dribbles_per90",
        "creative_activity_p90",
        "shots_per90",
        "successful_dribbles_per90",
    ],
    "Ball-winning wide defender": [
        "tackles_per90",
        "interceptions_per90",
        "defensive_duels_per90",
        "ball_winning_p90",
        "duel_success_rate",
        "crosses_per90",
    ],
    "Conservative long-ball fullback": [
        "long_passes_per90",
        "pass_completion_rate",
        "defensive_activity_p90",
        "clearances_per90",
        "defensive_duels_per90",
    ],
    "Secure possession centre back": [
        "passes_per90",
        "accurate_passes_per90",
        "pass_completion_rate",
        "long_passes_per90",
        "interceptions_per90",
    ],
    "Long-ball aerial stopper": [
        "clearances_per90",
        "defensive_duels_per90",
        "duels_won_per90",
        "duel_success_rate",
        "long_passes_per90",
    ],
    "Possession fullback": [
        "passes_per90",
        "accurate_passes_per90",
        "pass_completion_rate",
        "crosses_per90",
        "creative_activity_p90",
        "defensive_activity_p90",
    ],
    "Crossing chance-creation fullback": [
        "crosses_per90",
        "key_passes_per90",
        "creative_activity_p90",
        "passes_per90",
        "defensive_activity_p90",
    ],
    "Wide crossing midfielder": [
        "crosses_per90",
        "key_passes_per90",
        "creative_activity_p90",
        "passes_per90",
        "long_passes_per90",
    ],
    "Advanced creative midfielder": [
        "key_passes_per90",
        "creative_activity_p90",
        "passes_per90",
        "dribbles_per90",
        "pass_completion_rate",
    ],
    "Combative box-to-box midfielder": [
        "ball_winning_p90",
        "defensive_activity_p90",
        "duels_per90",
        "recoveries_per90",
        "passes_per90",
    ],
    "High-volume possession progressor": [
        "passes_per90",
        "accurate_passes_per90",
        "pass_completion_rate",
        "long_passes_per90",
        "creative_activity_p90",
    ],
    "Ball-winning holding midfielder": [
        "defensive_activity_p90",
        "ball_winning_p90",
        "interceptions_per90",
        "tackles_per90",
        "pass_completion_rate",
    ],
    "Defensive possession midfielder": [
        "passes_per90",
        "pass_completion_rate",
        "defensive_activity_p90",
        "recoveries_per90",
        "interceptions_per90",
    ],
}


def score_players_within_archetypes(players: pd.DataFrame, min_minutes: int = 900) -> pd.DataFrame:
    required = {"final_manual_label", "minutes"}
    missing = sorted(required - set(players.columns))
    if missing:
        raise ValueError(f"Player table missing required columns: {missing}")
    candidates = players.copy()
    candidates["minutes"] = pd.to_numeric(candidates["minutes"], errors="coerce").fillna(0.0)
    candidates = candidates[candidates["minutes"] >= min_minutes].copy()
    if candidates.empty:
        raise ValueError(f"No candidate players meet min_minutes={min_minutes}.")

    scored_frames = []
    for label, group in candidates.groupby("final_manual_label", sort=False):
        relevant = available_relevant_features(label, group)
        work = group.copy()
        if relevant:
            feature_percentiles = {}
            for feature in relevant:
                values = pd.to_numeric(work[feature], errors="coerce").fillna(0.0)
                feature_percentiles[feature] = values.rank(pct=True, method="average")
            percentile_df = pd.DataFrame(feature_percentiles, index=work.index)
            work["_feature_score"] = percentile_df.mean(axis=1)
            work["key_strengths_features"] = percentile_df.apply(top_strength_names, axis=1)
        else:
            work["_feature_score"] = 0.5
            work["key_strengths_features"] = "minutes reliability"
        work["_minutes_score"] = work["minutes"].rank(pct=True, method="average")
        work["player_score_within_archetype"] = (0.78 * work["_feature_score"] + 0.22 * work["_minutes_score"]).round(6)
        scored_frames.append(work)

    scored = pd.concat(scored_frames, ignore_index=True)
    return scored.sort_values(
        ["final_manual_label", "player_score_within_archetype", "minutes"],
        ascending=[True, False, False],
    ).reset_index(drop=True)


def select_players_for_template(
    players: pd.DataFrame,
    template: pd.DataFrame,
    role_mapping: pd.DataFrame,
    count_column: str,
    min_minutes: int = 900,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if count_column not in template.columns:
        raise ValueError(f"Template missing count column: {count_column}")
    scored = score_players_within_archetypes(players, min_minutes=min_minutes)
    role_lookup = role_mapping.set_index("final_manual_label")
    selected_rows = []
    fill_rows = []
    selected_player_ids: set[object] = set()

    ordered_template = template.sort_values([count_column, "target_minutes_share"], ascending=[False, False])
    for _, target in ordered_template.iterrows():
        label = target["final_manual_label"]
        requested = int(target[count_column])
        if requested <= 0:
            fill_rows.append(
                {
                    "final_manual_label": label,
                    "requested_players": requested,
                    "selected_players": 0,
                    "unfilled_players": 0,
                    "status": "not_requested",
                }
            )
            continue
        pool = scored[scored["final_manual_label"] == label].copy()
        picked = []
        for _, candidate in pool.iterrows():
            player_key = candidate.get("player_id", candidate.get("wyId", candidate.get("row_key")))
            if player_key in selected_player_ids:
                continue
            selected_player_ids.add(player_key)
            picked.append(candidate)
            if len(picked) == requested:
                break
        for rank, candidate in enumerate(picked, start=1):
            selected_rows.append(format_selected_player(candidate, role_lookup, rank))
        fill_rows.append(
            {
                "final_manual_label": label,
                "requested_players": requested,
                "selected_players": len(picked),
                "unfilled_players": max(0, requested - len(picked)),
                "status": "filled" if len(picked) == requested else "partially_filled",
            }
        )

    selected = pd.DataFrame(selected_rows)
    if selected.empty:
        selected = pd.DataFrame(columns=REQUIRED_SELECTED_PLAYER_COLUMNS)
    selected = selected.reset_index(drop=True)
    selected.insert(0, "selection_rank", range(1, len(selected) + 1))
    validate_selected_players(selected, min_minutes=min_minutes)
    return selected, pd.DataFrame(fill_rows)


def format_selected_player(candidate: pd.Series, role_lookup: pd.DataFrame, selection_rank_within_archetype: int) -> dict[str, object]:
    label = candidate["final_manual_label"]
    player = clean_text(candidate.get("shortName") or candidate.get("fullName") or candidate.get("player") or "")
    age = candidate.get("age_at_competition_midpoint", candidate.get("age", np.nan))
    caveat = (
        "Available-data historical Wyscout candidate, not a current-player claim; "
        "score is within archetype and uses minutes plus role-relevant actions."
    )
    return {
        "player": player,
        "team": clean_text(candidate.get("team_name", candidate.get("team", ""))),
        "competition": candidate.get("competition", ""),
        "final_manual_label": label,
        "role_group": role_lookup.loc[label, "role_group"] if label in role_lookup.index else candidate.get("macro_role_group", ""),
        "squad_role": role_lookup.loc[label, "squad_role"] if label in role_lookup.index else "",
        "minutes": round(float(candidate.get("minutes", 0.0)), 2),
        "player_score_within_archetype": float(candidate.get("player_score_within_archetype", 0.0)),
        "selection_rank_within_archetype": selection_rank_within_archetype,
        "key_strengths_features": candidate.get("key_strengths_features", ""),
        "height": candidate.get("height", ""),
        "weight": candidate.get("weight", ""),
        "foot": candidate.get("foot", ""),
        "age": age,
        "caveat": caveat,
    }


def clean_text(value: object) -> object:
    if not isinstance(value, str):
        return value
    if "\\u" not in value:
        return value
    try:
        return value.encode("utf-8").decode("unicode_escape")
    except UnicodeDecodeError:
        return value


def available_relevant_features(label: str, df: pd.DataFrame) -> list[str]:
    requested = ARCHETYPE_FEATURES.get(label, [])
    return [feature for feature in requested if feature in df.columns and pd.to_numeric(df[feature], errors="coerce").notna().any()]


def top_strength_names(row: pd.Series, n: int = 3) -> str:
    ordered = row.sort_values(ascending=False).head(n)
    return "; ".join(f"{feature} ({value:.2f})" for feature, value in ordered.items())


def validate_selected_players(selected: pd.DataFrame, min_minutes: int = 900) -> None:
    missing = sorted(set(REQUIRED_SELECTED_PLAYER_COLUMNS) - set(selected.columns))
    if missing:
        raise ValueError(f"Selected player table missing required columns: {missing}")
    if not selected.empty and (pd.to_numeric(selected["minutes"], errors="coerce") < min_minutes).any():
        raise ValueError("Selected player table contains players below the minimum minutes threshold.")


def build_candidate_summary(selection_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, table in selection_tables.items():
        for role_group, group in table.groupby("role_group"):
            rows.append(
                {
                    "selection": name,
                    "role_group": role_group,
                    "players": len(group),
                    "avg_score": round(float(group["player_score_within_archetype"].mean()), 3),
                    "avg_minutes": round(float(group["minutes"].mean()), 1),
                }
            )
    return pd.DataFrame(rows)


def select_available_goalkeepers(
    goalkeeper_archetypes: pd.DataFrame,
    count: int,
    min_minutes: int = 450,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if count <= 0:
        return pd.DataFrame(), {"requested": count, "selected": 0, "unfilled": 0, "status": "not_requested"}
    required = {"player", "team", "competition", "minutes", "final_gk_label"}
    missing = sorted(required - set(goalkeeper_archetypes.columns))
    if missing:
        raise ValueError(f"Goalkeeper archetype table missing columns: {missing}")
    pool = goalkeeper_archetypes.copy()
    pool["minutes"] = pd.to_numeric(pool["minutes"], errors="coerce").fillna(0.0)
    pool = pool[pool["minutes"] >= min_minutes].copy()
    if pool.empty:
        return pd.DataFrame(), {"requested": count, "selected": 0, "unfilled": count, "status": "no_eligible_goalkeepers"}
    score_columns = [column for column in ["passes_per90", "pass_completion", "long_passes_per90", "defensive_activity_per90"] if column in pool.columns]
    if score_columns:
        score = pd.DataFrame({column: pd.to_numeric(pool[column], errors="coerce").rank(pct=True) for column in score_columns})
        pool["_gk_profile_score"] = score.mean(axis=1)
    else:
        pool["_gk_profile_score"] = 0.5
    pool["_minutes_score"] = pool["minutes"].rank(pct=True)
    pool["player_score_within_archetype"] = (0.65 * pool["_gk_profile_score"] + 0.35 * pool["_minutes_score"]).round(6)
    selected = pool.sort_values(["player_score_within_archetype", "minutes"], ascending=[False, False]).head(count).copy()
    rows = []
    for idx, (_, row) in enumerate(selected.iterrows(), start=1):
        rows.append(
            {
                "selection_rank": idx,
                "player": row["player"],
                "team": row["team"],
                "competition": row["competition"],
                "final_manual_label": "Goalkeeper",
                "final_gk_label": row["final_gk_label"],
                "role_group": "goalkeeper",
                "squad_role": "goalkeeper",
                "minutes": round(float(row["minutes"]), 2),
                "player_score_within_archetype": float(row["player_score_within_archetype"]),
                "key_strengths_features": "; ".join(score_columns) if score_columns else "minutes reliability",
                "height": row.get("height", ""),
                "weight": row.get("weight", ""),
                "foot": row.get("foot", ""),
                "age": row.get("age", ""),
                "caveat": "Available-data Wyscout goalkeeper candidate; GK labels are auto-interpreted and lack shot-stopping data.",
            }
        )
    selected_table = pd.DataFrame(rows)
    return selected_table, {
        "requested": count,
        "selected": len(selected_table),
        "unfilled": max(0, count - len(selected_table)),
        "status": "filled" if len(selected_table) == count else "partially_filled",
    }


def current_player_template_columns() -> list[str]:
    return CURRENT_PLAYER_TEMPLATE_BASE_COLUMNS + CURRENT_PLAYER_FEATURE_COLUMNS


def write_current_player_input_template(path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    template = pd.DataFrame(columns=current_player_template_columns())
    template.to_csv(path, index=False)
    return template
