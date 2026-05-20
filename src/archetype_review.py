from pathlib import Path

import pandas as pd


GENERIC_FEATURE_TOKENS = {
    "duels_per90",
    "offensive_duels_per90",
    "offensive_duel_share",
    "defensive_duels_per90",
    "defensive_duel_share",
    "duel_intensity",
    "passes_per90",
    "accurate_passes_per90",
    "pass_accuracy",
    "pass_completion_rate",
    "shots_per90",
}


def find_duplicate_labels(labels: pd.DataFrame) -> pd.DataFrame:
    if "suggested_label" not in labels.columns:
        raise ValueError("labels table is missing suggested_label")
    counts = labels["suggested_label"].value_counts()
    duplicate_counts = counts[counts > 1]
    return (
        duplicate_counts.rename_axis("suggested_label")
        .reset_index(name="duplicate_count")
        .sort_values(["duplicate_count", "suggested_label"], ascending=[False, True])
    )


def build_label_audit(
    final_players: pd.DataFrame,
    summary: pd.DataFrame,
    top_players: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    required = ["final_archetype_id", "suggested_label", "number_of_players"]
    missing = [column for column in required if column not in labels.columns]
    if missing:
        raise ValueError(f"label suggestions missing required columns: {missing}")

    label_counts = labels["suggested_label"].value_counts().to_dict()
    rows = []

    for _, label_row in labels.sort_values("final_archetype_id").iterrows():
        archetype_id = label_row["final_archetype_id"]
        group = final_players[final_players["final_archetype_id"] == archetype_id]
        summary_row = _one_row(summary, archetype_id)
        top_group = top_players[top_players["final_archetype_id"] == archetype_id]

        high_features = _first_present(
            label_row,
            summary_row,
            ["top_high_features", "top_high_zscore_features"],
        )
        low_features = _first_present(
            label_row,
            summary_row,
            ["top_low_features", "top_low_zscore_features"],
        )
        top_names = top_group.sort_values("rank_by_minutes")["shortName"].dropna().astype(str)
        top_player_text = ", ".join(top_names.head(10).tolist())
        common_role_names = _role_composition_text(group)
        duplicate_count = int(label_counts.get(label_row["suggested_label"], 0))

        review_reasons = []
        if duplicate_count > 1:
            review_reasons.append("duplicated label")
        if int(label_row["number_of_players"]) < 40:
            review_reasons.append("small archetype")
        if top_high_features_are_generic(high_features):
            review_reasons.append("generic top high features")
        if top_players_have_mixed_roles(top_group):
            review_reasons.append("top players have mixed roles")
        if role_label_inconsistent(label_row.get("role_group", ""), label_row["suggested_label"]):
            review_reasons.append("role group and label may be inconsistent")

        rows.append(
            {
                "final_archetype_id": archetype_id,
                "current_suggested_label": label_row["suggested_label"],
                "number_of_players": int(label_row["number_of_players"]),
                "role_group": label_row.get("role_group", ""),
                "top_high_features": high_features,
                "top_low_features": low_features,
                "top_players_by_minutes": top_player_text,
                "average_height": label_row.get("average_height", pd.NA),
                "average_weight": label_row.get("average_weight", pd.NA),
                "average_age": label_row.get("average_age", pd.NA),
                "common_foot": label_row.get("common_foot", pd.NA),
                "common_role_names": common_role_names,
                "label_duplicate_count": duplicate_count,
                "needs_manual_review": bool(review_reasons),
                "reason_for_review": "; ".join(review_reasons),
            }
        )

    return pd.DataFrame(rows)


def top_high_features_are_generic(top_high_features: object) -> bool:
    features = split_features(top_high_features)
    if len(features) < 3:
        return True
    first_four = features[:4]
    generic_count = sum(feature in GENERIC_FEATURE_TOKENS for feature in first_four)
    specific_markers = [
        "cross",
        "key_pass",
        "assist",
        "goal",
        "tackle",
        "interception",
        "clearance",
        "long_pass",
        "foul",
        "creative",
        "ball_winning",
    ]
    has_specific = any(marker in " ".join(first_four) for marker in specific_markers)
    return generic_count >= 3 and not has_specific


def top_players_have_mixed_roles(top_players: pd.DataFrame) -> bool:
    if "role_name" not in top_players.columns or top_players.empty:
        return False
    roles = top_players["role_name"].dropna().astype(str)
    if roles.empty:
        return False
    top_share = roles.value_counts(normalize=True).iloc[0]
    return top_share < 0.8


def role_label_inconsistent(role_group: object, label: object) -> bool:
    role = str(role_group).lower()
    label_text = str(label).lower()
    if role == "attacker":
        return any(token in label_text for token in ["back", "defender", "centre back"])
    if role == "defender":
        return any(token in label_text for token in ["striker", "forward", "winger"])
    if role == "midfielder":
        return any(token in label_text for token in ["centre back", "fullback", "striker"])
    return False


def build_improved_label_suggestions(audit: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in audit.sort_values("final_archetype_id").iterrows():
        improved_label, confidence, note = suggest_improved_label(row)
        rows.append(
            {
                "final_archetype_id": row["final_archetype_id"],
                "old_label": row["current_suggested_label"],
                "improved_label": improved_label,
                "confidence_low_medium_high": confidence,
                "evidence_features": row["top_high_features"],
                "evidence_top_players": row["top_players_by_minutes"],
                "manual_review_note": note,
            }
        )
    return pd.DataFrame(rows)


def suggest_improved_label(row: pd.Series) -> tuple[str, str, str]:
    role_group = str(row.get("role_group", "")).lower()
    high_features = split_features(row.get("top_high_features", ""))
    low_features = split_features(row.get("top_low_features", ""))
    high = " ".join(high_features).lower()
    low = " ".join(low_features).lower()
    height = _to_float(row.get("average_height"))
    size = int(_to_float(row.get("number_of_players"), default=0))

    if role_group == "attacker":
        if "cross" in high and "duel" in high:
            label = "Duel-heavy crossing forward"
        elif "creative_activity" in high or "key_passes_per90" in high or "assists_per90" in high:
            label = "Creative inside forward"
        elif "goals_per90" in high and "key_passes" in high:
            label = "Creative shot-heavy forward"
        elif "goals_per90" in high and "shooting_intensity" in high:
            label = "Shot-heavy central finisher"
        elif "fouls_committed" in high and "shots_per90" in high and height >= 183:
            label = "Duel-heavy central striker"
        elif "fouls_committed" in high and "shots_per90" in high:
            label = "High-pressure shooting forward"
        elif "duel_intensity" in high:
            label = "Mobile pressing striker"
        else:
            label = "Hybrid attacking forward"
    elif role_group == "defender":
        if "crosses_per90" in high and ("key_passes_per90" in high or "creative_activity" in high):
            label = "Crossing chance-creation fullback"
        elif "crosses_per90" in high and "passes_per90" in high:
            label = "Possession fullback"
        elif "long_passes" in high and "clearances_per90" in high and height < 183:
            label = "Long-ball defensive fullback"
        elif "long_passes" in high and "clearances_per90" in high:
            label = "Long-ball aerial stopper"
        elif "pass_completion_rate" in high and height >= 185:
            label = "Secure possession centre back"
        elif "defensive_activity" in high and "tackles_per90" in high:
            label = "Ball-winning wide defender"
        elif "clearances_per90" in high:
            label = "Aerial clearing centre back"
        else:
            label = "Balanced defensive back"
    elif role_group == "midfielder":
        if "cross" in high:
            label = "Wide crossing midfielder"
        elif "creative_activity" in high or "key_passes_per90" in high or "assists_per90" in high:
            label = "Advanced creative midfielder"
        elif "defensive_activity" in high and "pass_accuracy" in high:
            label = "Defensive possession midfielder"
        elif "defensive_activity" in high and "ball_winning" in high:
            label = "Ball-winning holding midfielder"
        elif "fouls_committed" in high and "duels_per90" in high:
            label = "Combative box-to-box midfielder"
        elif "passes_per90" in high and "long_passes" in low:
            label = "High-volume possession progressor"
        elif "passes_per90" in high:
            label = "Deep progressive passer"
        else:
            label = "Balanced central midfielder"
    else:
        label = "Hybrid player profile"

    confidence = "high"
    note_parts = []
    if bool(row.get("needs_manual_review", False)):
        confidence = "medium"
        note_parts.append(str(row.get("reason_for_review", "")))
    if size < 40:
        confidence = "low"
        note_parts.append("small sample, inspect manually")
    if top_high_features_are_generic(row.get("top_high_features", "")):
        confidence = "medium" if confidence == "high" else confidence
        note_parts.append("high features are broad rather than position-specific")

    note = "; ".join(part for part in note_parts if part) or "Feature evidence is reasonably distinctive."
    return label, confidence, note


def update_label_review_file(
    old_labels: pd.DataFrame,
    improved: pd.DataFrame,
    audit: pd.DataFrame,
) -> pd.DataFrame:
    review = old_labels.merge(
        improved[["final_archetype_id", "improved_label"]],
        on="final_archetype_id",
        how="left",
    ).merge(
        audit[
            [
                "final_archetype_id",
                "current_suggested_label",
                "label_duplicate_count",
                "needs_manual_review",
                "reason_for_review",
            ]
        ],
        on="final_archetype_id",
        how="left",
    )
    review["final_manual_label"] = ""
    review["keep_cluster_yes_no"] = "yes"
    review["merge_candidate"] = review.apply(_merge_candidate_text, axis=1)
    review["split_candidate"] = review["number_of_players"].apply(
        lambda value: "review large cluster" if int(value) >= 180 else ""
    )
    review["notes"] = review["reason_for_review"].fillna("")
    return review


def build_duplicate_label_comparisons(
    audit: pd.DataFrame, improved: pd.DataFrame
) -> pd.DataFrame:
    merged = audit.merge(
        improved[["final_archetype_id", "improved_label"]],
        on="final_archetype_id",
        how="left",
    )
    duplicate_rows = merged[merged["label_duplicate_count"] > 1].copy()
    if duplicate_rows.empty:
        return pd.DataFrame(
            columns=[
                "duplicated_label",
                "final_archetype_id",
                "improved_label",
                "size",
                "high_features",
                "low_features",
                "top_players",
                "physical_metadata",
                "role_composition",
            ]
        )

    duplicate_rows["duplicated_label"] = duplicate_rows["current_suggested_label"]
    duplicate_rows["size"] = duplicate_rows["number_of_players"]
    duplicate_rows["high_features"] = duplicate_rows["top_high_features"]
    duplicate_rows["low_features"] = duplicate_rows["top_low_features"]
    duplicate_rows["top_players"] = duplicate_rows["top_players_by_minutes"]
    duplicate_rows["physical_metadata"] = duplicate_rows.apply(
        lambda row: (
            f"height={row['average_height']}, weight={row['average_weight']}, "
            f"age={row['average_age']}, foot={row['common_foot']}"
        ),
        axis=1,
    )
    duplicate_rows["role_composition"] = duplicate_rows["common_role_names"]
    return duplicate_rows[
        [
            "duplicated_label",
            "final_archetype_id",
            "improved_label",
            "size",
            "high_features",
            "low_features",
            "top_players",
            "physical_metadata",
            "role_composition",
        ]
    ].sort_values(["duplicated_label", "final_archetype_id"])


def write_reviewed_profiles(
    audit: pd.DataFrame,
    improved: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    table = audit.merge(
        improved,
        on="final_archetype_id",
        how="left",
    )
    for _, row in table.sort_values("final_archetype_id").iterrows():
        content = f"""# {row['final_archetype_id']}: {row['improved_label']}

## Labels

- Old suggested label: {row['current_suggested_label']}
- Improved suggested label: {row['improved_label']}
- Confidence: {row['confidence_low_medium_high']}

## Profile

- Role group: {row['role_group']}
- Number of players: {row['number_of_players']}
- Common role names: {row['common_role_names']}
- Average height: {row['average_height']}
- Average weight: {row['average_weight']}
- Average age: {row['average_age']}
- Common foot: {row['common_foot']}

## Player Evidence

- Top players by minutes: {row['top_players_by_minutes']}

## Feature Evidence

- Top high features: {row['top_high_features']}
- Top low features: {row['top_low_features']}

## Football Interpretation

{interpret_archetype(row)}

## Caveats

- This is an action-only clustering label. Physical data is descriptive only.
- Player rows are player-team-competition profiles, not always unique players.
- The label should be checked manually against the top players and feature evidence.

## Manual Review Questions

- Does the improved label fit the top players?
- Is this cluster distinct enough to keep separate?
- Should the final report rename, merge, or split this archetype?
"""
        path = output_dir / f"{safe_filename(row['final_archetype_id'])}.md"
        path.write_text(content, encoding="utf-8")


def interpret_archetype(row: pd.Series) -> str:
    label = str(row.get("improved_label", "profile")).lower()
    high = str(row.get("top_high_features", ""))
    low = str(row.get("top_low_features", ""))
    return (
        f"This archetype is best read as a {label}. The main evidence is high "
        f"`{high}` and low `{low}`. Treat this as a working scouting description, "
        "not a final manually verified role name."
    )


def split_features(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def safe_filename(value: object) -> str:
    return str(value).replace("/", "_").replace("\\", "_").replace(" ", "_")


def _first_present(row: pd.Series, fallback: pd.Series | None, columns: list[str]) -> str:
    for column in columns:
        if column in row and pd.notna(row[column]):
            return str(row[column])
    if fallback is not None:
        for column in columns:
            if column in fallback and pd.notna(fallback[column]):
                return str(fallback[column])
    return ""


def _one_row(summary: pd.DataFrame, archetype_id: object) -> pd.Series | None:
    if "final_archetype_id" not in summary.columns:
        return None
    match = summary[summary["final_archetype_id"] == archetype_id]
    if match.empty:
        return None
    return match.iloc[0]


def _role_composition_text(group: pd.DataFrame) -> str:
    if group.empty or "role_name" not in group.columns:
        return ""
    counts = group["role_name"].dropna().astype(str).value_counts()
    total = counts.sum()
    return ", ".join(
        f"{role}: {count} ({count / total:.0%})" for role, count in counts.items()
    )


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _merge_candidate_text(row: pd.Series) -> str:
    if int(row.get("label_duplicate_count", 0)) > 1:
        return f"review old label group: {row.get('current_suggested_label', row.get('suggested_label', ''))}"
    return ""
