from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.player_matching import CURRENT_PLAYER_FEATURE_COLUMNS


REQUIRED_CURRENT_PLAYER_COLUMNS = [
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

OPTIONAL_PERFORMANCE_COLUMNS = [
    "goals",
    "assists",
    "xg",
    "xa",
    "xag",
    "shots",
    "passes",
    "pass_completion",
    "progressive_passes",
    "carries",
    "progressive_carries",
    "tackles",
    "interceptions",
    "blocks",
    "clearances",
    "aerials_won",
    "aerials_lost",
    "shot_creating_actions",
    "crosses",
    "take_ons",
    "successful_take_ons",
]

FORBIDDEN_MATCHING_TOKENS = [
    "country",
    "nationality",
    "nation",
    "standings",
    "standing",
    "team_success",
    "team_points",
    "team_rank",
    "rank",
    "points",
    "odds",
    "bet",
    "bookmaker",
    "gambling",
    "wager",
]

DIRECT_FEATURE_MAP = {feature: feature for feature in CURRENT_PLAYER_FEATURE_COLUMNS}

RAW_COUNT_FEATURE_MAP = {
    "goals": "goals_per90",
    "assists": "assists_per90",
    "shots": "shots_per90",
    "passes": "passes_per90",
    "progressive_passes": "long_passes_per90",
    "carries": "dribbles_per90",
    "progressive_carries": "successful_dribbles_per90",
    "tackles": "tackles_per90",
    "interceptions": "interceptions_per90",
    "blocks": "defensive_activity_p90",
    "clearances": "clearances_per90",
    "aerials_won": "duels_won_per90",
    "aerials_lost": "defensive_duels_per90",
    "shot_creating_actions": "creative_activity_p90",
    "crosses": "crosses_per90",
    "take_ons": "dribbles_per90",
    "successful_take_ons": "successful_dribbles_per90",
}

RATE_FEATURE_MAP = {
    "pass_completion": "pass_completion_rate",
    "pass_completion_rate": "pass_completion_rate",
    "dribble_success_rate": "dribble_success_rate",
    "duel_success_rate": "duel_success_rate",
}

CURRENT_ONLY_FEATURE_MAP = {
    "xg": "xg_per90",
    "xa": "xa_per90",
    "xag": "xag_per90",
}

MIN_OVERLAP_FEATURES = 5


@dataclass
class CurrentValidationResult:
    exists: bool
    valid: bool
    message: str
    rows: int = 0
    current_documented: bool = False
    missing_required: list[str] | None = None
    forbidden_columns: list[str] | None = None


def validate_current_player_input_file(path: Path) -> tuple[CurrentValidationResult, pd.DataFrame, pd.DataFrame | None]:
    if not path.exists():
        result = CurrentValidationResult(
            exists=False,
            valid=False,
            message=f"Missing current-player input file: {path}",
            missing_required=REQUIRED_CURRENT_PLAYER_COLUMNS.copy(),
            forbidden_columns=[],
        )
        return result, validation_table_for_result(result), None

    data = pd.read_csv(path)
    result, validation = validate_current_player_dataframe(data)
    return result, validation, data


def validate_current_player_dataframe(data: pd.DataFrame) -> tuple[CurrentValidationResult, pd.DataFrame]:
    missing_required = [column for column in REQUIRED_CURRENT_PLAYER_COLUMNS if column not in data.columns]
    forbidden = find_forbidden_columns(data.columns)
    minutes_valid = "minutes" in data.columns and pd.to_numeric(data["minutes"], errors="coerce").notna().any()
    current_documented = has_current_source_documentation(data)
    valid = not missing_required and not forbidden and minutes_valid and not data.empty
    messages = []
    if missing_required:
        messages.append(f"Missing required columns: {missing_required}")
    if forbidden:
        messages.append(f"Forbidden matching/leakage columns present: {forbidden}")
    if not minutes_valid:
        messages.append("No numeric minutes values available.")
    if not current_documented:
        messages.append("Current-player source is not documented with a source/source_url column.")
    if data.empty:
        messages.append("Current-player input file has no rows.")
    if not messages:
        messages.append("Current-player input passed schema checks.")

    result = CurrentValidationResult(
        exists=True,
        valid=valid,
        message=" ".join(messages),
        rows=len(data),
        current_documented=current_documented,
        missing_required=missing_required,
        forbidden_columns=forbidden,
    )
    return result, build_validation_table(data, result)


def validation_table_for_result(result: CurrentValidationResult) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "check": "file_exists",
                "status": "pass" if result.exists else "fail",
                "details": result.message,
            },
            {
                "check": "required_columns",
                "status": "fail",
                "details": ", ".join(result.missing_required or []),
            },
        ]
    )


def build_validation_table(data: pd.DataFrame, result: CurrentValidationResult) -> pd.DataFrame:
    rows = [
        {
            "check": "file_exists",
            "status": "pass",
            "details": "Current-player input file was found.",
        },
        {
            "check": "row_count",
            "status": "pass" if len(data) > 0 else "fail",
            "details": str(len(data)),
        },
        {
            "check": "required_columns",
            "status": "pass" if not result.missing_required else "fail",
            "details": ", ".join(result.missing_required or []),
        },
        {
            "check": "minutes_numeric",
            "status": "pass" if "minutes" in data.columns and pd.to_numeric(data["minutes"], errors="coerce").notna().any() else "fail",
            "details": "At least one numeric minutes value is available.",
        },
        {
            "check": "forbidden_columns",
            "status": "pass" if not result.forbidden_columns else "fail",
            "details": ", ".join(result.forbidden_columns or []),
        },
        {
            "check": "source_documentation",
            "status": "pass" if result.current_documented else "warning",
            "details": "A source/source_url column is present." if result.current_documented else "Add source and source_url columns before making current-player claims.",
        },
    ]
    for column in OPTIONAL_PERFORMANCE_COLUMNS:
        rows.append(
            {
                "check": f"optional_column:{column}",
                "status": "present" if column in data.columns else "missing",
                "details": "Useful for matching" if column in data.columns else "Optional but improves archetype matching.",
            }
        )
    return pd.DataFrame(rows)


def find_forbidden_columns(columns: pd.Index | list[str]) -> list[str]:
    forbidden = []
    for column in columns:
        lower = str(column).lower()
        if any(token in lower for token in FORBIDDEN_MATCHING_TOKENS):
            forbidden.append(str(column))
    return forbidden


def has_current_source_documentation(data: pd.DataFrame) -> bool:
    source_columns = [column for column in ["source", "source_name", "source_url", "data_source"] if column in data.columns]
    if not source_columns:
        return False
    for column in source_columns:
        if data[column].dropna().astype(str).str.strip().ne("").any():
            return True
    return False


def build_current_player_feature_mapping(data: pd.DataFrame, prototype_features: list[str] | None = None) -> pd.DataFrame:
    prototype_set = set(prototype_features or [])
    rows = []
    for column in data.columns:
        if column in REQUIRED_CURRENT_PLAYER_COLUMNS:
            rows.append(mapping_row(column, "", "no", "required metadata, not a matching feature"))
            continue
        if column in {"source", "source_name", "source_url", "data_source"}:
            rows.append(mapping_row(column, "", "no", "source documentation only"))
            continue
        forbidden = find_forbidden_columns([column])
        if forbidden:
            rows.append(mapping_row(column, "", "no", "excluded leakage, nationality, betting, or team-success field"))
            continue
        mapped = map_current_column_to_project_feature(column)
        if not mapped:
            rows.append(mapping_row(column, "", "no", "no project-feature mapping available"))
            continue
        numeric = pd.to_numeric(data[column], errors="coerce").notna().any()
        overlaps = not prototype_set or mapped in prototype_set
        used = numeric and overlaps
        if used:
            reason = "numeric column maps to an overlapping Wyscout archetype feature"
        elif not numeric:
            reason = "mapped feature is non-numeric in current input"
        else:
            reason = "mapped feature is not available in Wyscout archetype prototypes"
        rows.append(mapping_row(column, mapped, "yes" if used else "no", reason))
    return pd.DataFrame(rows)


def mapping_row(column: str, mapped: str, used: str, reason: str) -> dict[str, str]:
    return {
        "current_player_column": column,
        "mapped_project_feature": mapped,
        "used_in_matching_yes_no": used,
        "reason": reason,
    }


def map_current_column_to_project_feature(column: str) -> str:
    lower = column.lower()
    if lower in DIRECT_FEATURE_MAP:
        return DIRECT_FEATURE_MAP[lower]
    if lower in RAW_COUNT_FEATURE_MAP:
        return RAW_COUNT_FEATURE_MAP[lower]
    if lower in RATE_FEATURE_MAP:
        return RATE_FEATURE_MAP[lower]
    if lower in CURRENT_ONLY_FEATURE_MAP:
        return CURRENT_ONLY_FEATURE_MAP[lower]
    return ""


def build_current_feature_matrix(data: pd.DataFrame, mapping: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    used = mapping[mapping["used_in_matching_yes_no"] == "yes"].copy()
    feature_frames = []
    feature_names = []
    minutes = pd.to_numeric(data["minutes"], errors="coerce").replace(0, np.nan)

    for _, row in used.iterrows():
        current_column = row["current_player_column"]
        mapped_feature = row["mapped_project_feature"]
        values = pd.to_numeric(data[current_column], errors="coerce")
        if current_column.lower() in RAW_COUNT_FEATURE_MAP:
            values = values * 90.0 / minutes
        values = values.replace([np.inf, -np.inf], np.nan)
        feature_frames.append(values.rename(mapped_feature))
        feature_names.append(mapped_feature)

    if not feature_frames:
        return pd.DataFrame(index=data.index), []

    matrix = pd.concat(feature_frames, axis=1)
    matrix = matrix.T.groupby(level=0).mean().T
    feature_names = list(matrix.columns)
    return matrix, feature_names


def build_archetype_matching_prototypes(
    wyscout_players: pd.DataFrame,
    zscores: pd.DataFrame | None = None,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "final_manual_label" not in wyscout_players.columns:
        raise ValueError("Wyscout player table missing final_manual_label.")
    if feature_columns is None:
        feature_columns = [
            column
            for column in CURRENT_PLAYER_FEATURE_COLUMNS + ["goals_per90", "assists_per90"]
            if column in wyscout_players.columns
        ]
    feature_columns = [
        column
        for column in feature_columns
        if column in wyscout_players.columns and pd.to_numeric(wyscout_players[column], errors="coerce").notna().any()
    ]
    if not feature_columns:
        raise ValueError("No numeric Wyscout prototype features available.")

    global_stats = []
    rows = []
    top_features = top_defining_feature_lookup(zscores)
    for feature in feature_columns:
        values = pd.to_numeric(wyscout_players[feature], errors="coerce")
        global_stats.append(
            {
                "feature": feature,
                "global_mean": float(values.mean()),
                "global_std": float(values.std(ddof=0)) if float(values.std(ddof=0)) > 0 else 1.0,
            }
        )
    global_df = pd.DataFrame(global_stats)

    for label, group in wyscout_players.groupby("final_manual_label"):
        for feature in feature_columns:
            values = pd.to_numeric(group[feature], errors="coerce")
            rows.append(
                {
                    "final_manual_label": label,
                    "feature": feature,
                    "prototype_mean": float(values.mean()),
                    "prototype_std": float(values.std(ddof=0)) if len(values.dropna()) > 1 else 0.0,
                    "players_in_archetype": int(len(group)),
                    "top_defining_features": "; ".join(top_features.get(label, [])),
                }
            )
    return pd.DataFrame(rows), global_df


def top_defining_feature_lookup(zscores: pd.DataFrame | None, n: int = 6) -> dict[str, list[str]]:
    if zscores is None or zscores.empty or not {"final_manual_label", "feature", "z_score"}.issubset(zscores.columns):
        return {}
    work = zscores.copy()
    work["abs_z"] = pd.to_numeric(work["z_score"], errors="coerce").abs()
    lookup = {}
    for label, group in work.groupby("final_manual_label"):
        lookup[label] = group.sort_values("abs_z", ascending=False).head(n)["feature"].tolist()
    return lookup


def match_current_players_to_archetypes(
    current_players: pd.DataFrame,
    prototypes: pd.DataFrame,
    global_stats: pd.DataFrame,
    feature_mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    current_matrix, overlap_features = build_current_feature_matrix(current_players, feature_mapping)
    prototype_features = set(prototypes["feature"])
    overlap_features = [feature for feature in overlap_features if feature in prototype_features]
    if not overlap_features:
        raise ValueError("No overlapping numeric features between current players and Wyscout prototypes.")

    stats = global_stats.set_index("feature")
    labels = sorted(prototypes["final_manual_label"].unique())
    proto_vectors = {}
    for label in labels:
        label_proto = prototypes[prototypes["final_manual_label"] == label].set_index("feature")
        vector = []
        for feature in overlap_features:
            mean = float(stats.loc[feature, "global_mean"])
            std = float(stats.loc[feature, "global_std"]) or 1.0
            vector.append((float(label_proto.loc[feature, "prototype_mean"]) - mean) / std)
        proto_vectors[label] = np.asarray(vector, dtype=float)

    current_vectors = []
    for _, row in current_matrix[overlap_features].iterrows():
        vector = []
        for feature in overlap_features:
            mean = float(stats.loc[feature, "global_mean"])
            std = float(stats.loc[feature, "global_std"]) or 1.0
            vector.append((float(row[feature]) - mean) / std if pd.notna(row[feature]) else 0.0)
        current_vectors.append(np.asarray(vector, dtype=float))

    rows = []
    for idx, vector in enumerate(current_vectors):
        sims = {label: cosine_similarity(vector, proto_vector) for label, proto_vector in proto_vectors.items()}
        ordered = sorted(sims.items(), key=lambda item: item[1], reverse=True)
        best_label, best_score = ordered[0]
        second_label, second_score = ordered[1] if len(ordered) > 1 else ("", np.nan)
        source = current_players.iloc[idx]
        rows.append(
            {
                "player": source.get("player", ""),
                "team": source.get("team", ""),
                "league": source.get("league", ""),
                "season": source.get("season", ""),
                "position": source.get("position", ""),
                "age": source.get("age", np.nan),
                "height": source.get("height", np.nan),
                "weight": source.get("weight", np.nan),
                "foot": source.get("foot", ""),
                "source": source.get("source", ""),
                "source_url": source.get("source_url", ""),
                "source_season_status": source.get("source_season_status", ""),
                "source_notes": source.get("source_notes", ""),
                "minutes": source.get("minutes", np.nan),
                "best_matching_archetype": best_label,
                "second_best_archetype": second_label,
                "archetype_similarity_score": round(float(best_score), 6),
                "second_similarity_score": round(float(second_score), 6) if pd.notna(second_score) else np.nan,
                "confidence_flag": confidence_flag(best_score, len(overlap_features)),
                "overlap_feature_count": len(overlap_features),
                "overlap_features": "; ".join(overlap_features),
                "currentness_caveat": currentness_caveat(current_players),
            }
        )
    matches = pd.DataFrame(rows)
    quality = build_match_quality(matches, overlap_features)
    return matches, quality


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def confidence_flag(score: float, feature_count: int) -> str:
    if feature_count >= 8 and score >= 0.55:
        return "high"
    if feature_count >= MIN_OVERLAP_FEATURES and score >= 0.25:
        return "medium"
    return "low"


def currentness_caveat(current_players: pd.DataFrame) -> str:
    if has_current_source_documentation(current_players):
        return "Input contains source documentation; verify season/source before current-player claims."
    return "Input source is not fully documented; do not claim current-player status without source verification."


def build_match_quality(matches: pd.DataFrame, overlap_features: list[str]) -> pd.DataFrame:
    rows = [
        {"metric": "current_player_rows", "value": len(matches), "notes": "Rows matched to archetypes"},
        {"metric": "overlap_feature_count", "value": len(overlap_features), "notes": "; ".join(overlap_features)},
        {
            "metric": "minimum_overlap_warning",
            "value": "yes" if len(overlap_features) < MIN_OVERLAP_FEATURES else "no",
            "notes": f"At least {MIN_OVERLAP_FEATURES} overlapping features is preferred.",
        },
    ]
    if not matches.empty:
        rows.extend(
            [
                {
                    "metric": "high_confidence_matches",
                    "value": int((matches["confidence_flag"] == "high").sum()),
                    "notes": "Cosine similarity and overlap-count based flag.",
                },
                {
                    "metric": "medium_confidence_matches",
                    "value": int((matches["confidence_flag"] == "medium").sum()),
                    "notes": "Cosine similarity and overlap-count based flag.",
                },
                {
                    "metric": "low_confidence_matches",
                    "value": int((matches["confidence_flag"] == "low").sum()),
                    "notes": "Cosine similarity and overlap-count based flag.",
                },
            ]
        )
    return pd.DataFrame(rows)


def select_current_squad(
    matches: pd.DataFrame,
    template: pd.DataFrame,
    count_column: str,
    min_minutes: int = 900,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"player", "best_matching_archetype", "archetype_similarity_score", "minutes"}
    missing = sorted(required - set(matches.columns))
    if missing:
        raise ValueError(f"Current match table missing columns: {missing}")
    pool = matches.copy()
    pool["minutes"] = pd.to_numeric(pool["minutes"], errors="coerce").fillna(0.0)
    pool = pool[pool["minutes"] >= min_minutes].copy()
    if pool.empty:
        return pd.DataFrame(), pd.DataFrame(
            [{"status": "not_run", "reason": f"No current players meet min_minutes={min_minutes}."}]
        )
    pool["_minutes_reliability"] = pool["minutes"].rank(pct=True)
    pool["_age_score"] = age_balance_score(pool["age"]) if "age" in pool.columns else 0.5
    pool["current_player_selection_score"] = (
        0.72 * pd.to_numeric(pool["archetype_similarity_score"], errors="coerce").fillna(0.0)
        + 0.20 * pool["_minutes_reliability"]
        + 0.08 * pool["_age_score"]
    ).round(6)

    selected_rows = []
    fill_rows = []
    selected_players: set[str] = set()
    ordered_template = template.sort_values([count_column, "target_minutes_share"], ascending=[False, False])
    for _, target in ordered_template.iterrows():
        label = target["final_manual_label"]
        target_role = target.get("role_group", role_group_from_archetype(label))
        requested = int(target[count_column])
        if requested <= 0:
            fill_rows.append(fill_row(label, requested, 0, "not_requested"))
            continue
        picked = []
        for candidates, basis in [
            (pool[pool["best_matching_archetype"] == label], "best_archetype"),
            (pool[pool["second_best_archetype"] == label], "second_best_archetype"),
            (pool[pool["best_matching_archetype"].map(role_group_from_archetype) == target_role], "same_role_fallback"),
        ]:
            candidates = candidates.sort_values(
                ["current_player_selection_score", "minutes"],
                ascending=[False, False],
            )
            for _, candidate in candidates.iterrows():
                key = unique_current_player_key(candidate)
                if key in selected_players:
                    continue
                selected_players.add(key)
                picked.append((candidate, basis))
                if len(picked) == requested:
                    break
            if len(picked) == requested:
                break
        for rank, (candidate, basis) in enumerate(picked, start=1):
            selected_rows.append(format_current_selection(candidate, label, rank, basis))
        fill_rows.append(fill_row(label, requested, len(picked), "filled" if len(picked) == requested else "partially_filled"))

    selected = pd.DataFrame(selected_rows)
    if not selected.empty:
        selected = selected.reset_index(drop=True)
        selected.insert(0, "selection_rank", range(1, len(selected) + 1))
    return selected, pd.DataFrame(fill_rows)


def select_recent_goalkeepers_from_current_input(
    current_players: pd.DataFrame,
    count: int,
    min_minutes: int = 900,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if count <= 0:
        return pd.DataFrame(), {"requested": count, "selected": 0, "unfilled": 0, "status": "not_requested"}
    required = {"player", "team", "league", "season", "position", "minutes"}
    missing = sorted(required - set(current_players.columns))
    if missing:
        raise ValueError(f"Current-player input missing goalkeeper selection columns: {missing}")
    pool = current_players[current_players["position"].fillna("").astype(str).str.contains("GK", case=False, na=False)].copy()
    pool["minutes"] = pd.to_numeric(pool["minutes"], errors="coerce").fillna(0.0)
    pool = pool[pool["minutes"] >= min_minutes].copy()
    if pool.empty:
        return pd.DataFrame(), {"requested": count, "selected": 0, "unfilled": count, "status": "no_eligible_recent_goalkeepers"}
    pool["_minutes_score"] = pool["minutes"].rank(pct=True)
    for optional in ["passes", "pass_completion", "crosses", "interceptions"]:
        if optional in pool.columns:
            pool[f"_{optional}_score"] = pd.to_numeric(pool[optional], errors="coerce").rank(pct=True)
    score_cols = [column for column in pool.columns if column.startswith("_") and column.endswith("_score")]
    pool["current_player_selection_score"] = pool[score_cols].mean(axis=1).round(6)
    selected = pool.sort_values(["current_player_selection_score", "minutes"], ascending=[False, False]).head(count)
    rows = []
    for idx, (_, row) in enumerate(selected.iterrows(), start=1):
        source_status = row.get("source_season_status", "")
        caveat = "Recent FBref goalkeeper selected mostly by minutes/reliability; no shot-stopping match features available."
        if source_status == "recent_not_current":
            caveat = "Generated from recent FBref data, not a true current-player claim. " + caveat
        rows.append(
            {
                "selection_rank": idx,
                "player": row.get("player", ""),
                "team": row.get("team", ""),
                "league": row.get("league", ""),
                "season": row.get("season", ""),
                "position": row.get("position", ""),
                "requested_archetype": "Goalkeeper",
                "best_matching_archetype": "Goalkeeper",
                "second_best_archetype": "",
                "role_group": "goalkeeper",
                "selection_match_basis": "goalkeeper_minutes_reliability",
                "archetype_similarity_score": np.nan,
                "current_player_selection_score": row.get("current_player_selection_score", np.nan),
                "confidence_flag": "low",
                "minutes": row.get("minutes", np.nan),
                "age": row.get("age", np.nan),
                "height": row.get("height", np.nan),
                "weight": row.get("weight", np.nan),
                "foot": row.get("foot", ""),
                "source": row.get("source", ""),
                "source_url": row.get("source_url", ""),
                "source_season_status": source_status,
                "overlap_feature_count": 0,
                "caveat": caveat,
            }
        )
    selected_table = pd.DataFrame(rows)
    return selected_table, {
        "requested": count,
        "selected": len(selected_table),
        "unfilled": max(0, count - len(selected_table)),
        "status": "filled" if len(selected_table) == count else "partially_filled",
    }


def age_balance_score(values: pd.Series) -> pd.Series:
    age = pd.to_numeric(values, errors="coerce")
    score = 1.0 - ((age - 27.0).abs() / 12.0)
    return score.clip(lower=0.0, upper=1.0).fillna(0.5)


def unique_current_player_key(row: pd.Series) -> str:
    return "|".join(str(row.get(column, "")) for column in ["player", "team", "league", "season"])


def fill_row(label: str, requested: int, selected: int, status: str) -> dict[str, object]:
    return {
        "final_manual_label": label,
        "requested_players": requested,
        "selected_players": selected,
        "unfilled_players": max(0, requested - selected),
        "status": status,
    }


def format_current_selection(row: pd.Series, requested_label: str, rank_within_archetype: int, match_basis: str) -> dict[str, object]:
    source_status = str(row.get("source_season_status", ""))
    caveat = row.get("currentness_caveat", "")
    if source_status == "recent_not_current":
        caveat = "Generated from recent FBref data, not a true current-player claim. " + str(caveat)
    return {
        "player": row.get("player", ""),
        "team": row.get("team", ""),
        "league": row.get("league", ""),
        "season": row.get("season", ""),
        "position": row.get("position", ""),
        "requested_archetype": requested_label,
        "best_matching_archetype": row.get("best_matching_archetype", ""),
        "second_best_archetype": row.get("second_best_archetype", ""),
        "role_group": role_group_from_archetype(requested_label),
        "selection_match_basis": match_basis,
        "archetype_similarity_score": row.get("archetype_similarity_score", np.nan),
        "current_player_selection_score": row.get("current_player_selection_score", np.nan),
        "selection_rank_within_archetype": rank_within_archetype,
        "confidence_flag": row.get("confidence_flag", ""),
        "minutes": row.get("minutes", np.nan),
        "age": row.get("age", np.nan),
        "height": row.get("height", np.nan),
        "weight": row.get("weight", np.nan),
        "foot": row.get("foot", ""),
        "source": row.get("source", ""),
        "source_url": row.get("source_url", ""),
        "source_season_status": source_status,
        "overlap_feature_count": row.get("overlap_feature_count", np.nan),
        "caveat": caveat,
    }


def role_group_from_archetype(label: object) -> str:
    text = str(label).lower()
    if "goalkeeper" in text:
        return "goalkeeper"
    if any(token in text for token in ["forward", "striker", "finisher"]):
        return "attacker"
    if any(token in text for token in ["midfielder", "progressor"]):
        return "midfielder"
    return "defender"


def write_missing_current_data_doc(path: Path, expected_input_path: Path) -> None:
    text = f"""# Current Player Data Missing

Phase 4.2 needs a documented current-player feature dataset before it can produce current-player archetype matches or candidate squads.

Expected file:

`{expected_input_path}`

Required columns:

{format_column_list(REQUIRED_CURRENT_PLAYER_COLUMNS)}

Useful optional performance columns:

{format_column_list(OPTIONAL_PERFORMANCE_COLUMNS)}

Rules:

- Do not claim players are current unless the input file documents the current season and source.
- Do not use betting odds or gambling data.
- Do not include country, nationality, standings, team-success, points, or rank fields as matching inputs.
- The existing Wyscout data in this project is historical/open data, not a current-player feed.
"""
    path.write_text(text, encoding="utf-8")


def format_column_list(columns: list[str]) -> str:
    return "\n".join(f"- `{column}`" for column in columns)
