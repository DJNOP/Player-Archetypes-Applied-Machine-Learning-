from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.goalkeeper_features import goalkeeper_numeric_feature_columns


GK_CLUSTER_RANDOM_STATE = 42


def cluster_goalkeepers(
    gk: pd.DataFrame,
    min_minutes: float = 450,
    k_values: range = range(2, 7),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    work = gk[pd.to_numeric(gk["minutes"], errors="coerce").fillna(0) >= min_minutes].copy()
    if len(work) < 10:
        raise ValueError("Not enough goalkeeper rows with sufficient minutes to cluster.")
    features = goalkeeper_numeric_feature_columns(work)
    if len(features) < 2:
        raise ValueError("Not enough numeric goalkeeper features to cluster.")

    matrix = work[features].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    scaler = StandardScaler()
    x = scaler.fit_transform(matrix)
    experiments = []
    labels_by_key = {}

    for method in ["kmeans", "gmm"]:
        for k in k_values:
            if k >= len(work):
                continue
            if method == "kmeans":
                model = KMeans(n_clusters=k, n_init=50, random_state=GK_CLUSTER_RANDOM_STATE)
                labels = model.fit_predict(x)
            else:
                model = GaussianMixture(n_components=k, random_state=GK_CLUSTER_RANDOM_STATE, covariance_type="full")
                labels = model.fit_predict(x)
            counts = pd.Series(labels).value_counts()
            if counts.min() < 5:
                silhouette = np.nan
            else:
                silhouette = float(silhouette_score(x, labels))
            experiments.append(
                {
                    "method": method,
                    "k": k,
                    "rows": len(work),
                    "features": len(features),
                    "silhouette": silhouette,
                    "min_cluster_size": int(counts.min()),
                    "max_cluster_size": int(counts.max()),
                }
            )
            labels_by_key[(method, k)] = labels

    experiments_df = pd.DataFrame(experiments)
    best = choose_goalkeeper_cluster_setup(experiments_df)
    chosen_labels = labels_by_key[(best["method"], int(best["k"]))]
    work["gk_cluster"] = chosen_labels
    work["gk_archetype_id"] = work["gk_cluster"].map(lambda value: f"gk_{int(value)}")
    zscores = build_goalkeeper_zscores(work, features)
    labels = assign_goalkeeper_labels(zscores)
    work["final_gk_label"] = work["gk_archetype_id"].map(labels)
    work["label_status"] = "auto_interpreted"
    zscores["final_gk_label"] = zscores["gk_archetype_id"].map(labels)

    pca = PCA(n_components=2, random_state=GK_CLUSTER_RANDOM_STATE)
    coords = pca.fit_transform(x)
    work["gk_pca_1"] = coords[:, 0]
    work["gk_pca_2"] = coords[:, 1]

    summary = build_goalkeeper_archetype_summary(work, features)
    top_players = build_goalkeeper_top_players(work)
    return work.reset_index(drop=True), experiments_df, summary, top_players, zscores, features


def choose_goalkeeper_cluster_setup(experiments: pd.DataFrame) -> pd.Series:
    valid = experiments.dropna(subset=["silhouette"]).copy()
    valid = valid[valid["min_cluster_size"] >= 5]
    if valid.empty:
        return experiments.sort_values(["min_cluster_size", "k"], ascending=[False, True]).iloc[0]
    return valid.sort_values(["silhouette", "min_cluster_size"], ascending=[False, False]).iloc[0]


def build_goalkeeper_zscores(gk: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    global_mean = gk[features].mean(numeric_only=True)
    global_std = gk[features].std(ddof=0, numeric_only=True).replace(0, 1.0)
    for archetype_id, group in gk.groupby("gk_archetype_id"):
        cluster_mean = group[features].mean(numeric_only=True)
        for feature in features:
            rows.append(
                {
                    "gk_archetype_id": archetype_id,
                    "feature": feature,
                    "cluster_mean": float(cluster_mean[feature]),
                    "global_mean": float(global_mean[feature]),
                    "z_score": float((cluster_mean[feature] - global_mean[feature]) / global_std[feature]),
                }
            )
    return pd.DataFrame(rows)


def assign_goalkeeper_labels(zscores: pd.DataFrame) -> dict[str, str]:
    labels = {}
    used = set()
    for archetype_id, group in zscores.groupby("gk_archetype_id"):
        high = group.sort_values("z_score", ascending=False).head(5)["feature"].tolist()
        low = group.sort_values("z_score", ascending=True).head(3)["feature"].tolist()
        label = interpret_goalkeeper_label(high, low)
        if label in used:
            label = f"{label} {archetype_id.upper()}"
        labels[archetype_id] = label
        used.add(label)
    return labels


def interpret_goalkeeper_label(high: list[str], low: list[str]) -> str:
    high_text = " ".join(high)
    if "long_passes_per90" in high or "long_pass_share" in high:
        return "Direct distribution goalkeeper"
    if "passes_per90" in high or "completed_passes_per90" in high or "pass_completion" in high:
        return "Possession distribution goalkeeper"
    if "interceptions_per90" in high or "clearances_per90" in high or "defensive_activity_per90" in high:
        return "Active sweeper goalkeeper"
    if "duels_per90" in high or "duel_success_rate" in high:
        return "Box-command goalkeeper"
    return "Conservative line goalkeeper"


def build_goalkeeper_archetype_summary(gk: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for archetype_id, group in gk.groupby("gk_archetype_id"):
        rows.append(
            {
                "gk_archetype_id": archetype_id,
                "final_gk_label": group["final_gk_label"].iloc[0],
                "label_status": group["label_status"].iloc[0],
                "players": len(group),
                "avg_minutes": round(float(group["minutes"].mean()), 1),
                "top_features": ", ".join(top_features_for_group(group, gk, features)),
            }
        )
    return pd.DataFrame(rows).sort_values("gk_archetype_id")


def build_goalkeeper_top_players(gk: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    rows = []
    for archetype_id, group in gk.groupby("gk_archetype_id"):
        ordered = group.sort_values("minutes", ascending=False).head(n)
        for rank, (_, row) in enumerate(ordered.iterrows(), start=1):
            rows.append(
                {
                    "gk_archetype_id": archetype_id,
                    "final_gk_label": row["final_gk_label"],
                    "rank": rank,
                    "player": row["player"],
                    "team": row["team"],
                    "competition": row["competition"],
                    "minutes": row["minutes"],
                }
            )
    return pd.DataFrame(rows)


def top_features_for_group(group: pd.DataFrame, all_gk: pd.DataFrame, features: list[str], n: int = 4) -> list[str]:
    means = group[features].mean(numeric_only=True)
    global_means = all_gk[features].mean(numeric_only=True)
    global_std = all_gk[features].std(ddof=0, numeric_only=True).replace(0, 1.0)
    z = ((means - global_means) / global_std).sort_values(ascending=False)
    return z.head(n).index.tolist()
