from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


def scale_fbref_features(feature_matrix: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    return scaler.fit_transform(feature_matrix), scaler


def fit_predict_method(
    scaled_features: np.ndarray,
    method: str,
    k: int,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=30, random_state=random_state).fit_predict(scaled_features)
    if method == "gmm":
        return GaussianMixture(
            n_components=k,
            covariance_type="diag",
            n_init=3,
            reg_covar=1e-5,
            random_state=random_state,
        ).fit_predict(scaled_features)
    if method == "agglomerative":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(scaled_features)
    raise ValueError(f"Unsupported clustering method: {method}")


def evaluate_clustering(
    scaled_features: np.ndarray,
    labels: np.ndarray,
    method: str,
    mode: str,
    role_group: str,
    k: int,
    feature_count: int,
    stability_ari: float | None = None,
) -> dict:
    sizes = pd.Series(labels).value_counts()
    metrics = calculate_metrics(scaled_features, labels)
    warning = cluster_size_warning(sizes)
    return {
        "method": method,
        "mode": mode,
        "role_group": role_group,
        "k": k,
        "number_of_rows": len(labels),
        "number_of_features": feature_count,
        "silhouette_score": metrics["silhouette_score"],
        "davies_bouldin_score": metrics["davies_bouldin_score"],
        "calinski_harabasz_score": metrics["calinski_harabasz_score"],
        "smallest_cluster_size": int(sizes.min()),
        "largest_cluster_size": int(sizes.max()),
        "cluster_size_ratio": round(float(sizes.max() / sizes.min()), 3),
        "stability_ari": stability_ari,
        "warning": warning,
    }


def calculate_metrics(scaled_features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return {
            "silhouette_score": np.nan,
            "davies_bouldin_score": np.nan,
            "calinski_harabasz_score": np.nan,
        }
    sample_size = min(2000, len(labels))
    return {
        "silhouette_score": float(
            silhouette_score(
                scaled_features,
                labels,
                sample_size=sample_size if len(labels) > sample_size else None,
                random_state=RANDOM_STATE,
            )
        ),
        "davies_bouldin_score": float(davies_bouldin_score(scaled_features, labels)),
        "calinski_harabasz_score": float(calinski_harabasz_score(scaled_features, labels)),
    }


def cluster_size_warning(
    sizes: pd.Series,
    min_cluster_size: int = 20,
    ratio_threshold: float = 20.0,
) -> str:
    if sizes.empty:
        return "no_clusters"
    if sizes.min() < min_cluster_size:
        return "tiny_cluster"
    if sizes.max() / sizes.min() > ratio_threshold:
        return "very_imbalanced"
    return ""


def estimate_seed_stability(
    scaled_features: np.ndarray,
    method: str,
    k: int,
    seeds: list[int] | None = None,
    max_rows: int = 2000,
) -> float | None:
    if method == "agglomerative":
        return None
    seeds = seeds or [11, 42, 99]
    sample = scaled_features
    if len(sample) > max_rows:
        rng = np.random.default_rng(RANDOM_STATE)
        indices = rng.choice(len(sample), size=max_rows, replace=False)
        sample = sample[indices]

    labels = [fit_predict_method(sample, method, k, random_state=seed) for seed in seeds]
    if len(labels) < 2:
        return None
    scores = []
    base = labels[0]
    for other in labels[1:]:
        scores.append(adjusted_rand_score(base, other))
    return float(np.mean(scores))


def choose_best_result(results: pd.DataFrame) -> pd.Series:
    candidates = results.copy()
    stable = candidates[candidates["warning"].fillna("") == ""]
    if not stable.empty:
        candidates = stable
    return candidates.sort_values(
        ["silhouette_score", "stability_ari", "davies_bouldin_score"],
        ascending=[False, False, True],
    ).iloc[0]


def calculate_feature_zscores(
    players: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    feature_columns: list[str],
    cluster_col: str = "cluster",
) -> pd.DataFrame:
    global_mean = feature_matrix.mean()
    global_std = feature_matrix.std(ddof=0).replace(0, np.nan)
    combined = pd.concat([players[[cluster_col]].reset_index(drop=True), feature_matrix], axis=1)
    rows = []
    for cluster, group in combined.groupby(cluster_col):
        means = group[feature_columns].mean()
        for feature in feature_columns:
            z = (means[feature] - global_mean[feature]) / global_std[feature]
            rows.append(
                {
                    "cluster": cluster,
                    "feature": feature,
                    "cluster_mean": means[feature],
                    "global_mean": global_mean[feature],
                    "z_score": 0.0 if pd.isna(z) else float(z),
                }
            )
    return pd.DataFrame(rows)


def summarize_fbref_clusters(
    players: pd.DataFrame,
    feature_zscores: pd.DataFrame,
    top_n_players: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    top_rows = []
    for cluster, group in players.groupby("cluster"):
        group = group.sort_values("minutes", ascending=False)
        z = feature_zscores[feature_zscores["cluster"] == cluster]
        high = z.sort_values("z_score", ascending=False).head(8)["feature"].tolist()
        low = z.sort_values("z_score", ascending=True).head(8)["feature"].tolist()
        summary_rows.append(
            {
                "cluster": cluster,
                "player_count": len(group),
                "avg_minutes": round(float(group["minutes"].mean()), 1),
                "common_pos": _mode(group, "pos"),
                "common_role_group": _mode(group, "role_group"),
                "common_leagues": _top_values(group, "league"),
                "top_high_features": ", ".join(high),
                "top_low_features": ", ".join(low),
            }
        )
        for rank, (_, player) in enumerate(group.head(top_n_players).iterrows(), start=1):
            top_rows.append(
                {
                    "cluster": cluster,
                    "rank_by_minutes": rank,
                    "player": player.get("player"),
                    "team": player.get("team"),
                    "season": player.get("season"),
                    "league": player.get("league"),
                    "pos": player.get("pos"),
                    "minutes": player.get("minutes"),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(top_rows)


def warn_if_many_tiny_clusters(results: pd.DataFrame) -> None:
    tiny = results[results["warning"] == "tiny_cluster"]
    if len(tiny) > 0:
        warnings.warn(f"{len(tiny)} FBref clustering configurations produced tiny clusters.")


def _mode(df: pd.DataFrame, column: str) -> object:
    if column not in df.columns:
        return pd.NA
    values = df[column].dropna()
    if values.empty:
        return pd.NA
    return values.value_counts().index[0]


def _top_values(df: pd.DataFrame, column: str, n: int = 3) -> str:
    if column not in df.columns:
        return ""
    counts = df[column].dropna().astype(str).value_counts().head(n)
    return ", ".join(f"{name}: {count}" for name, count in counts.items())
