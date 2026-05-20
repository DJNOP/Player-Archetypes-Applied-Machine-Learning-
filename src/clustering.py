import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.wyscout_features import WYSCOUT_ACTION_COLUMNS


DEFAULT_RANDOM_STATE = 42

METADATA_COLUMNS = {
    "player_id",
    "wyId",
    "shortName",
    "fullName",
    "firstName",
    "middleName",
    "lastName",
    "team",
    "currentTeamId",
    "currentNationalTeamId",
    "primary_team_id",
    "country",
    "birthArea_name",
    "passportArea_name",
    "role_name",
    "position",
    "foot",
    "birthDate",
    "feature_normalization",
}

PHYSICAL_FEATURES = ["height", "weight", "age_at_competition_midpoint"]

RATE_FEATURES = [
    "pass_accuracy",
    "key_passes_per_pass",
    "assists_per_pass",
    "crosses_per_pass",
    "long_passes_per_pass",
    "goal_conversion",
    "dribble_success_rate",
    "duel_win_rate",
    "offensive_duel_share",
    "defensive_duel_share",
    "tackle_share_of_defensive_duels",
]


def build_rate_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["pass_accuracy"] = _safe_ratio(result, "accurate_passes", "passes")
    result["key_passes_per_pass"] = _safe_ratio(result, "key_passes", "passes")
    result["assists_per_pass"] = _safe_ratio(result, "assists", "passes")
    result["crosses_per_pass"] = _safe_ratio(result, "crosses", "passes")
    result["long_passes_per_pass"] = _safe_ratio(result, "long_passes", "passes")
    result["goal_conversion"] = _safe_ratio(result, "goals", "shots")
    result["dribble_success_rate"] = _safe_ratio(
        result, "successful_dribbles", "dribbles"
    )
    result["duel_win_rate"] = _safe_ratio(result, "duels_won", "duels")
    result["offensive_duel_share"] = _safe_ratio(result, "offensive_duels", "duels")
    result["defensive_duel_share"] = _safe_ratio(result, "defensive_duels", "duels")
    result["tackle_share_of_defensive_duels"] = _safe_ratio(
        result, "tackles", "defensive_duels"
    )
    return result


def select_clustering_features(
    df: pd.DataFrame, feature_set: str = "action_physical"
) -> list[str]:
    if feature_set not in {"action_only", "action_physical"}:
        raise ValueError(
            "feature_set must be either 'action_only' or 'action_physical'."
        )

    per90_features = [
        f"{column}_per90"
        for column in WYSCOUT_ACTION_COLUMNS
        if f"{column}_per90" in df.columns
    ]
    rate_features = [column for column in RATE_FEATURES if column in df.columns]
    selected = per90_features + rate_features

    if feature_set == "action_physical":
        selected += [column for column in PHYSICAL_FEATURES if column in df.columns]

    selected = [column for column in selected if column not in METADATA_COLUMNS]
    selected = _drop_unusable_numeric_features(df, selected)
    if not selected:
        raise ValueError("No usable numeric clustering features were selected.")
    return selected


def prepare_clustering_data(
    player_features: pd.DataFrame,
    min_minutes: float = 900,
    feature_set: str = "action_physical",
    exclude_goalkeepers: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    required = ["minutes"]
    _require_columns(player_features, required, "Wyscout player features")

    work = build_rate_features(player_features)
    work = work[pd.to_numeric(work["minutes"], errors="coerce") >= min_minutes].copy()

    if exclude_goalkeepers and "role_name" in work.columns:
        work = work[work["role_name"].fillna("") != "Goalkeeper"].copy()

    if len(work) < 20:
        raise ValueError(
            f"Only {len(work)} players remain after filtering. "
            "Lower --min-minutes or check the input data."
        )

    feature_columns = select_clustering_features(work, feature_set=feature_set)
    feature_matrix = work[feature_columns].apply(pd.to_numeric, errors="coerce")
    feature_matrix = feature_matrix.replace([np.inf, -np.inf], np.nan)
    feature_matrix = feature_matrix.fillna(feature_matrix.median(numeric_only=True))
    feature_matrix = feature_matrix.fillna(0.0)

    work = work.reset_index(drop=True)
    feature_matrix = feature_matrix.reset_index(drop=True)
    return work, feature_matrix, feature_columns


def build_feature_missingness_table(feature_matrix: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in feature_matrix.columns:
        missing_count = int(feature_matrix[column].isna().sum())
        rows.append(
            {
                "feature": column,
                "row_count": len(feature_matrix),
                "missing_count": missing_count,
                "missing_pct": round(missing_count / len(feature_matrix) * 100, 2),
                "unique_non_missing": int(feature_matrix[column].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_pct", "feature"], ascending=[False, True])


def build_feature_summary_table(feature_matrix: pd.DataFrame) -> pd.DataFrame:
    return feature_matrix.describe().T.reset_index(names="feature")


def scale_features(feature_matrix: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_matrix)
    return scaled, scaler


def run_pca(
    scaled_features: np.ndarray, feature_columns: list[str]
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    pca = PCA(n_components=2, random_state=DEFAULT_RANDOM_STATE)
    coordinates = pca.fit_transform(scaled_features)
    loadings = pd.DataFrame(
        {
            "feature": feature_columns,
            "pca_1_loading": pca.components_[0],
            "pca_2_loading": pca.components_[1],
        }
    )
    explained = pd.DataFrame(
        {
            "component": ["pca_1", "pca_2"],
            "explained_variance_ratio": pca.explained_variance_ratio_,
        }
    )
    return coordinates, loadings, explained


def calculate_silhouette_scores(
    scaled_features: np.ndarray,
    k_min: int = 3,
    k_max: int = 12,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    max_allowed = min(k_max, len(scaled_features) - 1)
    if max_allowed < k_min:
        raise ValueError("Not enough rows to calculate silhouette scores.")

    rows = []
    for k in range(k_min, max_allowed + 1):
        labels = KMeans(
            n_clusters=k,
            n_init=50,
            random_state=random_state,
        ).fit_predict(scaled_features)
        rows.append(
            {
                "k": k,
                "silhouette_score": silhouette_score(scaled_features, labels),
            }
        )
    return pd.DataFrame(rows)


def choose_k(
    silhouette_scores: pd.DataFrame,
    requested_k: int | None = None,
    preferred_k: int = 8,
    clear_margin: float = 0.05,
) -> int:
    available = set(silhouette_scores["k"].astype(int))
    if requested_k is not None:
        if requested_k not in available:
            raise ValueError(f"Requested k={requested_k} is not available: {sorted(available)}")
        return int(requested_k)

    best_row = silhouette_scores.sort_values("silhouette_score", ascending=False).iloc[0]
    best_k = int(best_row["k"])
    if preferred_k not in available:
        return best_k

    preferred_score = float(
        silhouette_scores.loc[
            silhouette_scores["k"] == preferred_k, "silhouette_score"
        ].iloc[0]
    )
    if float(best_row["silhouette_score"]) >= preferred_score + clear_margin:
        return best_k
    return preferred_k


def run_kmeans(
    scaled_features: np.ndarray,
    k: int,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=50, random_state=random_state).fit_predict(
        scaled_features
    )


def calculate_cluster_feature_zscores(
    players: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    _require_columns(players, ["cluster"], "clustered players")
    combined = pd.concat([players[["cluster"]].reset_index(drop=True), feature_matrix], axis=1)
    global_mean = feature_matrix.mean()
    global_std = feature_matrix.std(ddof=0).replace(0, np.nan)

    rows = []
    for cluster, cluster_df in combined.groupby("cluster"):
        cluster_means = cluster_df[feature_columns].mean()
        for feature in feature_columns:
            z_score = (cluster_means[feature] - global_mean[feature]) / global_std[feature]
            rows.append(
                {
                    "cluster": cluster,
                    "feature": feature,
                    "cluster_mean": cluster_means[feature],
                    "global_mean": global_mean[feature],
                    "z_score": 0.0 if pd.isna(z_score) else float(z_score),
                }
            )
    return pd.DataFrame(rows)


def summarize_clusters(
    players: pd.DataFrame,
    feature_zscores: pd.DataFrame,
    top_n_players: int = 10,
    top_n_features: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _require_columns(players, ["cluster", "minutes"], "clustered players")

    rows = []
    top_player_rows = []
    for cluster, cluster_df in players.groupby("cluster"):
        cluster_df = cluster_df.sort_values("minutes", ascending=False)
        zscores = feature_zscores[feature_zscores["cluster"] == cluster]
        high_features = (
            zscores.sort_values("z_score", ascending=False)
            .head(top_n_features)["feature"]
            .tolist()
        )
        low_features = (
            zscores.sort_values("z_score", ascending=True)
            .head(top_n_features)["feature"]
            .tolist()
        )

        rows.append(
            {
                "cluster": cluster,
                "player_count": int(len(cluster_df)),
                "avg_minutes": round(float(cluster_df["minutes"].mean()), 1),
                "most_common_role_name": _mode_value(cluster_df, "role_name"),
                "most_common_position": _mode_value(cluster_df, "position"),
                "avg_height": _mean_if_present(cluster_df, "height"),
                "avg_weight": _mean_if_present(cluster_df, "weight"),
                "avg_age": _mean_if_present(cluster_df, "age_at_competition_midpoint"),
                "most_common_foot": _mode_value(cluster_df, "foot"),
                "top_high_zscore_features": ", ".join(high_features),
                "top_low_zscore_features": ", ".join(low_features),
            }
        )

        for rank, (_, player) in enumerate(cluster_df.head(top_n_players).iterrows(), start=1):
            top_player_rows.append(
                {
                    "cluster": cluster,
                    "rank_by_minutes": rank,
                    "player_id": player.get("player_id"),
                    "shortName": player.get("shortName"),
                    "fullName": player.get("fullName"),
                    "role_name": player.get("role_name"),
                    "currentTeamId": player.get("currentTeamId"),
                    "minutes": player.get("minutes"),
                }
            )

    return (
        pd.DataFrame(rows).sort_values("cluster"),
        pd.DataFrame(top_player_rows).sort_values(["cluster", "rank_by_minutes"]),
    )


def validate_archetype_output(path: Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing archetype output file: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Archetype output has no rows: {path}")

    errors = []
    if not ({"player_name", "shortName"} & set(df.columns)):
        errors.append("Expected either player_name or shortName.")
    if not ({"team", "currentTeamId"} & set(df.columns)):
        errors.append("Expected either team or currentTeamId.")

    required = ["cluster", "pca_1", "pca_2", "minutes"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}.")

    for column in ["cluster", "pca_1", "pca_2"]:
        if column in df.columns and df[column].isna().any():
            errors.append(f"Column {column} contains NaNs.")

    if "cluster" in df.columns and df["cluster"].nunique(dropna=True) < 3:
        errors.append("Expected at least 3 clusters.")

    if errors:
        raise ValueError(" ".join(errors))

    warnings_list = []
    cluster_sizes = df["cluster"].value_counts().sort_index()
    tiny_clusters = cluster_sizes[cluster_sizes < 5]
    if not tiny_clusters.empty:
        message = f"Clusters with fewer than 5 players: {tiny_clusters.to_dict()}"
        warnings.warn(message, UserWarning)
        warnings_list.append(message)

    return warnings_list


def _safe_ratio(df: pd.DataFrame, numerator: str, denominator: str) -> pd.Series:
    if numerator not in df.columns or denominator not in df.columns:
        return pd.Series(0.0, index=df.index)
    numerator_values = pd.to_numeric(df[numerator], errors="coerce").fillna(0.0)
    denominator_values = pd.to_numeric(df[denominator], errors="coerce").fillna(0.0)
    return np.where(denominator_values > 0, numerator_values / denominator_values, 0.0)


def _drop_unusable_numeric_features(df: pd.DataFrame, columns: list[str]) -> list[str]:
    usable = []
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce")
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            continue
        if finite.nunique() <= 1:
            continue
        usable.append(column)
    return usable


def _mode_value(df: pd.DataFrame, column: str) -> object:
    if column not in df.columns:
        return pd.NA
    values = df[column].dropna()
    if values.empty:
        return pd.NA
    return values.value_counts().index[0]


def _mean_if_present(df: pd.DataFrame, column: str) -> float | pd._libs.missing.NAType:
    if column not in df.columns:
        return pd.NA
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        return pd.NA
    return round(float(values.mean()), 2)


def _require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
