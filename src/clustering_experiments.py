import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.clustering import (
    DEFAULT_RANDOM_STATE,
    METADATA_COLUMNS,
    PHYSICAL_FEATURES,
    RATE_FEATURES,
    build_rate_features,
    scale_features,
)
from src.wyscout_features import WYSCOUT_ACTION_COLUMNS


EXTRA_METADATA_COLUMNS = {
    "competition",
    "row_key",
    "team_id",
    "team_name",
    "team_official_name",
    "birthArea",
    "passportArea",
    "nationality",
    "role_group",
    "archetype_id",
}

METADATA_LEAKAGE_COLUMNS = METADATA_COLUMNS | EXTRA_METADATA_COLUMNS

DERIVED_PROFILE_FEATURES = [
    "pass_completion_rate",
    "duel_success_rate",
    "xg_per_shot",
    "defensive_activity_p90",
    "ball_winning_p90",
    "creative_activity_p90",
    "crossing_intensity",
    "shooting_intensity",
    "duel_intensity",
]


def create_derived_profile_features(df: pd.DataFrame) -> pd.DataFrame:
    result = build_rate_features(df)
    result["pass_completion_rate"] = _safe_ratio(result, "accurate_passes", "passes")
    result["duel_success_rate"] = _safe_ratio(result, "duels_won", "duels")
    result["xg_per_shot"] = _safe_ratio(result, "xg", "shots")

    result["defensive_activity_p90"] = _sum_existing(
        result, ["tackles_per90", "interceptions_per90", "defensive_duels_per90"]
    )
    result["ball_winning_p90"] = _sum_existing(
        result, ["tackles_per90", "interceptions_per90", "recoveries_per90"]
    )
    result["creative_activity_p90"] = _sum_existing(
        result, ["key_passes_per90", "assists_per90", "shot_assists_per90"]
    )
    result["crossing_intensity"] = _safe_ratio(result, "crosses_per90", "passes_per90")

    total_actions = _sum_existing(
        result,
        [
            "passes_per90",
            "shots_per90",
            "duels_per90",
            "crosses_per90",
            "interceptions_per90",
            "clearances_per90",
            "fouls_committed_per90",
        ],
    )
    result["total_actions_per90"] = total_actions
    result["shooting_intensity"] = _safe_ratio_series(
        result.get("shots_per90", 0.0), total_actions
    )
    result["duel_intensity"] = _safe_ratio_series(
        result.get("duels_per90", 0.0), total_actions
    )

    return result


def select_experiment_features(
    df: pd.DataFrame, feature_set: str = "action_physical"
) -> list[str]:
    if feature_set not in {"action_only", "action_physical"}:
        raise ValueError("feature_set must be action_only or action_physical.")

    per90_features = [
        f"{column}_per90"
        for column in WYSCOUT_ACTION_COLUMNS
        if f"{column}_per90" in df.columns
    ]
    rate_features = [column for column in RATE_FEATURES if column in df.columns]
    derived_features = [
        column for column in DERIVED_PROFILE_FEATURES if column in df.columns
    ]
    features = per90_features + rate_features + derived_features

    if feature_set == "action_physical":
        features += [column for column in PHYSICAL_FEATURES if column in df.columns]

    validate_no_metadata_leakage(features)
    return _drop_unusable_numeric_features(df, features)


def prepare_experiment_data(
    df: pd.DataFrame,
    min_minutes: float,
    feature_set: str,
    exclude_goalkeepers: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if "minutes" not in df.columns:
        raise ValueError("Input player features are missing required column: minutes")

    work = create_derived_profile_features(df)
    work = work[pd.to_numeric(work["minutes"], errors="coerce") >= min_minutes].copy()
    if exclude_goalkeepers and "role_name" in work.columns:
        work = work[work["role_name"].fillna("") != "Goalkeeper"].copy()

    work["role_group"] = work.apply(assign_role_group, axis=1)
    feature_columns = select_experiment_features(work, feature_set)
    feature_matrix = work[feature_columns].apply(pd.to_numeric, errors="coerce")
    feature_matrix = feature_matrix.replace([np.inf, -np.inf], np.nan)
    feature_matrix = feature_matrix.fillna(feature_matrix.median(numeric_only=True))
    feature_matrix = feature_matrix.fillna(0.0)
    validate_no_metadata_leakage(feature_columns)

    return work.reset_index(drop=True), feature_matrix.reset_index(drop=True), feature_columns


def assign_role_group(row: pd.Series) -> str:
    role = str(row.get("role_name", "")).lower()
    position = str(row.get("position", "")).lower()
    text = f"{role} {position}"

    if "defender" in text or "back" in text:
        return "defender"
    if "midfielder" in text or "midfield" in text:
        return "midfielder"
    if "forward" in text or "striker" in text or "wing" in text or "attack" in text:
        return "attacker"
    return "wide_other"


def evaluate_method_k(
    feature_matrix: pd.DataFrame,
    method: str,
    k: int,
    feature_set: str,
    mode: str,
    role_group: str | None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, np.ndarray]:
    if len(feature_matrix) <= k:
        raise ValueError("k must be smaller than number of players.")

    scaled, _ = scale_features(feature_matrix)
    labels = fit_predict_clusters(scaled, method, k, random_state=random_state)
    metrics = calculate_cluster_metrics(scaled, labels)
    sizes = pd.Series(labels).value_counts()

    warning = ""
    if sizes.min() < 5:
        warning = "tiny_cluster"
    elif sizes.max() / sizes.min() > 12:
        warning = "very_imbalanced"

    row = {
        "method": method,
        "feature_set": feature_set,
        "mode": mode,
        "role_group": role_group if role_group is not None else "all",
        "k": k,
        "number_of_players": len(feature_matrix),
        "number_of_features": feature_matrix.shape[1],
        "silhouette_score": metrics["silhouette_score"],
        "davies_bouldin_score": metrics["davies_bouldin_score"],
        "calinski_harabasz_score": metrics["calinski_harabasz_score"],
        "smallest_cluster_size": int(sizes.min()),
        "largest_cluster_size": int(sizes.max()),
        "cluster_size_ratio": round(float(sizes.max() / sizes.min()), 3),
        "warning": warning,
    }
    return pd.DataFrame([row]), labels


def fit_predict_clusters(
    scaled_features: np.ndarray,
    method: str,
    k: int,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> np.ndarray:
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=50, random_state=random_state).fit_predict(
            scaled_features
        )
    if method == "gmm":
        return GaussianMixture(
            n_components=k,
            covariance_type="diag",
            n_init=5,
            random_state=random_state,
        ).fit_predict(scaled_features)
    if method == "agglomerative":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(
            scaled_features
        )
    raise ValueError(f"Unsupported clustering method: {method}")


def calculate_cluster_metrics(
    scaled_features: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        return {
            "silhouette_score": np.nan,
            "davies_bouldin_score": np.nan,
            "calinski_harabasz_score": np.nan,
        }
    return {
        "silhouette_score": float(silhouette_score(scaled_features, labels)),
        "davies_bouldin_score": float(davies_bouldin_score(scaled_features, labels)),
        "calinski_harabasz_score": float(calinski_harabasz_score(scaled_features, labels)),
    }


def select_best_result(results: pd.DataFrame) -> pd.Series:
    candidates = results.copy()
    stable = candidates[
        (candidates["smallest_cluster_size"] >= 5)
        & (candidates["cluster_size_ratio"] <= 12)
    ]
    if not stable.empty:
        candidates = stable
    return candidates.sort_values(
        ["silhouette_score", "davies_bouldin_score"],
        ascending=[False, True],
    ).iloc[0]


def validate_no_metadata_leakage(feature_columns: list[str]) -> None:
    leaked = [
        column
        for column in feature_columns
        if column in METADATA_LEAKAGE_COLUMNS
        or any(token in column.lower() for token in ["country", "passport", "birtharea"])
        or column.lower() in {"role", "role_name", "position", "foot", "team"}
    ]
    if leaked:
        raise ValueError(f"Metadata columns leaked into clustering features: {leaked}")


def validate_experiment_outputs(
    all_features_path: Path,
    results_path: Path,
    best_summary_path: Path,
    best_top_players_path: Path,
    best_zscores_path: Path,
    rows_before_filter: int,
    rows_after_filter: int,
    feature_columns: list[str],
) -> list[str]:
    for path in [all_features_path, results_path, best_summary_path, best_top_players_path, best_zscores_path]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing expected experiment output: {path}")

    validate_no_metadata_leakage(feature_columns)

    warnings_list = []
    if rows_before_filter < 500:
        message = f"Only {rows_before_filter} rows available before filtering."
        warnings.warn(message, UserWarning)
        warnings_list.append(message)
    if rows_after_filter < 300:
        message = f"Only {rows_after_filter} rows available after filtering."
        warnings.warn(message, UserWarning)
        warnings_list.append(message)
    return warnings_list


def _safe_ratio(df: pd.DataFrame, numerator: str, denominator: str) -> pd.Series:
    if numerator not in df.columns or denominator not in df.columns:
        return pd.Series(0.0, index=df.index)
    return _safe_ratio_series(df[numerator], df[denominator])


def _safe_ratio_series(numerator: object, denominator: object) -> pd.Series:
    numerator_values = pd.Series(numerator).astype(float)
    denominator_values = pd.Series(denominator).astype(float)
    return pd.Series(
        np.where(denominator_values > 0, numerator_values / denominator_values, 0.0),
        index=denominator_values.index,
    )


def _sum_existing(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    existing = [column for column in columns if column in df.columns]
    if not existing:
        return pd.Series(0.0, index=df.index)
    return df[existing].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1)


def _drop_unusable_numeric_features(df: pd.DataFrame, columns: list[str]) -> list[str]:
    usable = []
    seen = set()
    for column in columns:
        if column in seen or column not in df.columns:
            continue
        seen.add(column)
        values = pd.to_numeric(df[column], errors="coerce")
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty or finite.nunique() <= 1:
            continue
        usable.append(column)
    if not usable:
        raise ValueError("No usable experiment features were selected.")
    return usable

