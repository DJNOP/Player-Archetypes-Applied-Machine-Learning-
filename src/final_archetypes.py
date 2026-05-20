import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from src.clustering import DEFAULT_RANDOM_STATE, PHYSICAL_FEATURES, scale_features
from src.clustering_experiments import validate_no_metadata_leakage


MACRO_CLUSTER_CONFIG = {
    "attacker": {"method": "kmeans", "k": 3},
    "midfielder": {"method": "kmeans", "k": 3},
    "defender": {"method": "gmm", "k": 3},
}


def create_archetype_id(role_group: str, cluster: object) -> str:
    return f"{role_group}_{cluster}"


def validate_action_only_feature_columns(feature_columns: list[str]) -> None:
    validate_no_metadata_leakage(feature_columns)
    leaked_physical = [column for column in feature_columns if column in PHYSICAL_FEATURES]
    if leaked_physical:
        raise ValueError(
            f"Physical columns leaked into action_only clustering features: {leaked_physical}"
        )


def fit_macro_archetypes(
    players: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    rows = []

    for role_group, config in MACRO_CLUSTER_CONFIG.items():
        group_players = players[players["role_group"] == role_group].copy()
        if group_players.empty:
            continue

        group_features = feature_matrix.loc[group_players.index].reset_index(drop=True)
        labels = _fit_labels(
            group_features,
            method=config["method"],
            k=config["k"],
            random_state=random_state,
        )
        group_players["macro_role_group"] = role_group
        group_players["macro_cluster"] = labels
        group_players["macro_archetype_id"] = [
            create_archetype_id(role_group, label) for label in labels
        ]
        group_players["macro_method"] = config["method"]
        group_players["macro_k"] = config["k"]
        rows.append(group_players)

    if not rows:
        raise ValueError("No macro archetype rows were created.")

    return pd.concat(rows).sort_index()


def select_subcluster_labels(
    feature_matrix: pd.DataFrame,
    min_players_for_subclustering: int = 80,
    min_final_size: int = 15,
    k_min: int = 2,
    k_max: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    n_players = len(feature_matrix)
    warnings_list = []

    if n_players < min_players_for_subclustering:
        return (
            np.zeros(n_players, dtype=int),
            pd.DataFrame(
                [
                    {
                        "tested_k": 1,
                        "silhouette_score": np.nan,
                        "smallest_cluster_size": n_players,
                        "largest_cluster_size": n_players,
                        "selected": True,
                        "decision": "single_subcluster_macro_too_small",
                    }
                ]
            ),
            warnings_list,
        )

    scaled, _ = scale_features(feature_matrix)
    rows = []
    best_labels = None
    for k in range(k_min, min(k_max, n_players - 1) + 1):
        labels = KMeans(
            n_clusters=k, n_init=50, random_state=random_state
        ).fit_predict(scaled)
        sizes = pd.Series(labels).value_counts()
        valid = int(sizes.min()) >= min_final_size
        score = silhouette_score(scaled, labels) if len(set(labels)) > 1 else np.nan
        rows.append(
            {
                "tested_k": k,
                "silhouette_score": score,
                "smallest_cluster_size": int(sizes.min()),
                "largest_cluster_size": int(sizes.max()),
                "selected": False,
                "decision": "valid" if valid else "rejected_tiny_subcluster",
            }
        )

    selection = pd.DataFrame(rows)
    valid_rows = selection[selection["decision"] == "valid"].copy()
    if valid_rows.empty:
        message = (
            f"No valid sub-k avoided clusters smaller than {min_final_size}; "
            "using one subcluster."
        )
        warnings_list.append(message)
        warnings.warn(message, UserWarning)
        selection.loc[len(selection)] = {
            "tested_k": 1,
            "silhouette_score": np.nan,
            "smallest_cluster_size": n_players,
            "largest_cluster_size": n_players,
            "selected": True,
            "decision": "fallback_single_subcluster",
        }
        return np.zeros(n_players, dtype=int), selection, warnings_list

    best_score = valid_rows["silhouette_score"].max()
    candidates = valid_rows[valid_rows["silhouette_score"] >= best_score - 0.02]
    selected_k = int(candidates.sort_values("tested_k").iloc[0]["tested_k"])
    best_labels = KMeans(
        n_clusters=selected_k, n_init=50, random_state=random_state
    ).fit_predict(scaled)
    selection.loc[selection["tested_k"] == selected_k, "selected"] = True
    selection.loc[selection["tested_k"] == selected_k, "decision"] = (
        "selected_best_simple_k"
    )
    return best_labels, selection, warnings_list


def assign_sub_archetypes(
    macro_players: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    min_players_for_subclustering: int = 80,
    min_final_size: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    final_parts = []
    selection_rows = []
    warnings_list = []

    for macro_id, group_players in macro_players.groupby("macro_archetype_id"):
        group_features = feature_matrix.loc[group_players.index].reset_index(drop=True)
        labels, selection, group_warnings = select_subcluster_labels(
            group_features,
            min_players_for_subclustering=min_players_for_subclustering,
            min_final_size=min_final_size,
        )

        group_players = group_players.copy()
        group_players["sub_cluster"] = [f"s{label}" for label in labels]
        group_players["sub_archetype_id"] = [
            f"{macro_id}_{sub_cluster}" for sub_cluster in group_players["sub_cluster"]
        ]
        group_players["final_archetype_id"] = group_players["sub_archetype_id"]
        final_parts.append(group_players)

        selection = selection.copy()
        selection.insert(0, "macro_archetype_id", macro_id)
        selection.insert(1, "macro_size", len(group_players))
        selection_rows.append(selection)
        warnings_list.extend([f"{macro_id}: {warning}" for warning in group_warnings])

    final_players = pd.concat(final_parts).sort_index()
    selection_table = pd.concat(selection_rows, ignore_index=True)
    final_sizes = final_players["final_archetype_id"].value_counts()
    tiny = final_sizes[final_sizes < min_final_size]
    if not tiny.empty:
        message = f"Final archetypes below {min_final_size} players: {tiny.to_dict()}"
        warnings_list.append(message)
        warnings.warn(message, UserWarning)

    return final_players, selection_table, warnings_list


def suggest_label(role_group: str, high_features: list[str], low_features: list[str]) -> str:
    high = " ".join(high_features).lower()

    if role_group == "defender":
        if "cross" in high or "key_pass" in high or "creative" in high:
            return "Attacking fullback"
        if (
            "pass_completion" in high
            or "pass_accuracy" in high
            or "passes_per90" in high
            or "long_pass" in high
        ):
            return "Ball-playing centre back"
        if "tackle" in high or "ball_winning" in high or "defensive_activity" in high:
            return "Aggressive ball-winning defender"
        if "clearance" in high or "defensive_duel_share" in high:
            return "Aerial stopper"
        return "Defensive fullback"

    if role_group == "midfielder":
        if "cross" in high:
            return "Wide playmaker"
        if "creative" in high or "key_pass" in high or "assist" in high:
            return "Creative midfielder"
        if "pass" in high:
            return "Progressive passer"
        if "foul" in high or "duels_per90" in high or "offensive_duel_share" in high:
            return "Box-to-box midfielder"
        if "tackle" in high or "ball_winning" in high or "defensive_duel" in high:
            return "Ball-winning midfielder"
        return "Box-to-box midfielder"

    if role_group == "attacker":
        if "cross" in high:
            return "Crossing winger"
        if "goal" in high and "shot" in high:
            return "Penalty-box finisher"
        if "creative" in high or "assist" in high or "key_pass" in high:
            return "Inside forward"
        if "offensive_duel" in high or "duel_intensity" in high or "foul" in high:
            return "Pressing forward"
        return "Target striker"

    return "Hybrid player profile"


def build_label_suggestions(
    final_players: pd.DataFrame,
    feature_zscores: pd.DataFrame,
    top_n_features: int = 6,
    top_n_players: int = 6,
) -> pd.DataFrame:
    rows = []
    for archetype_id, group in final_players.groupby("final_archetype_id"):
        role_group = group["macro_role_group"].mode().iloc[0]
        zscores = feature_zscores[feature_zscores["cluster"] == archetype_id]
        high_features = (
            zscores.sort_values("z_score", ascending=False)
            .head(top_n_features)["feature"]
            .tolist()
        )
        low_features = (
            zscores.sort_values("z_score")
            .head(top_n_features)["feature"]
            .tolist()
        )
        top_players = (
            group.sort_values("minutes", ascending=False)
            .head(top_n_players)["shortName"]
            .astype(str)
            .tolist()
        )
        label = suggest_label(role_group, high_features, low_features)
        rows.append(
            {
                "final_archetype_id": archetype_id,
                "role_group": role_group,
                "suggested_label": label,
                "top_high_features": ", ".join(high_features),
                "top_low_features": ", ".join(low_features),
                "top_players": ", ".join(top_players),
                "number_of_players": len(group),
                "average_height": round(float(group["height"].mean()), 2),
                "average_weight": round(float(group["weight"].mean()), 2),
                "average_age": round(float(group["age_at_competition_midpoint"].mean()), 2),
                "common_foot": group["foot"].mode().iloc[0],
                "notes_for_manual_review": "Auto-label based on z-score features; review manually.",
            }
        )
    return pd.DataFrame(rows).sort_values(["role_group", "final_archetype_id"])


def validate_final_archetypes(
    path,
    feature_columns: list[str],
    min_final_size: int = 15,
) -> list[str]:
    df = pd.read_csv(path)
    required = [
        "player_id",
        "shortName",
        "competition",
        "team_name",
        "role_group",
        "macro_archetype_id",
        "final_archetype_id",
        "suggested_label",
        "minutes",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Final archetype output missing columns: {missing}")
    if df["final_archetype_id"].isna().any():
        raise ValueError("final_archetype_id contains missing values.")

    validate_action_only_feature_columns(feature_columns)

    warnings_list = []
    sizes = df["final_archetype_id"].value_counts()
    tiny = sizes[sizes < min_final_size]
    if not tiny.empty:
        message = f"Final archetypes below {min_final_size} players: {tiny.to_dict()}"
        warnings.warn(message, UserWarning)
        warnings_list.append(message)
    return warnings_list


def _fit_labels(
    feature_matrix: pd.DataFrame,
    method: str,
    k: int,
    random_state: int,
) -> np.ndarray:
    scaled, _ = scale_features(feature_matrix)
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=50, random_state=random_state).fit_predict(
            scaled
        )
    if method == "gmm":
        return GaussianMixture(
            n_components=k,
            covariance_type="diag",
            n_init=5,
            random_state=random_state,
        ).fit_predict(scaled)
    raise ValueError(f"Unsupported macro method: {method}")
