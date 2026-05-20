import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    FBREF_PLAYER_SEASON_FEATURES_PATH,
    LATEST_FIGURES_DIR,
    LATEST_TABLES_DIR,
)
from src.fbref_clustering import (  # noqa: E402
    calculate_feature_zscores,
    choose_best_result,
    estimate_seed_stability,
    evaluate_clustering,
    fit_predict_method,
    scale_fbref_features,
    summarize_fbref_clusters,
    warn_if_many_tiny_clusters,
)
from src.fbref_features import (  # noqa: E402
    get_fbref_feature_groups,
    missing_advanced_feature_groups,
    prepare_fbref_clustering_data,
)


RESULTS_PATH = LATEST_TABLES_DIR / "fbref_clustering_experiment_results.csv"
BEST_SUMMARY_PATH = LATEST_TABLES_DIR / "fbref_best_cluster_summary.csv"
BEST_TOP_PLAYERS_PATH = LATEST_TABLES_DIR / "fbref_best_cluster_top_players.csv"
BEST_ZSCORES_PATH = LATEST_TABLES_DIR / "fbref_best_cluster_feature_zscores.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare FBref clustering methods.")
    parser.add_argument("--min-minutes", type=float, default=900)
    parser.add_argument(
        "--exclude-goalkeepers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--methods", default="kmeans,gmm,agglomerative")
    parser.add_argument("--flat-k-min", type=int, default=8)
    parser.add_argument("--flat-k-max", type=int, default=60)
    parser.add_argument("--role-k-min", type=int, default=3)
    parser.add_argument("--role-k-max", type=int, default=15)
    parser.add_argument(
        "--max-agglomerative-rows",
        type=int,
        default=5000,
        help="Deterministic sample size for agglomerative clustering when data is large.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not FBREF_PLAYER_SEASON_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing FBref feature table: {FBREF_PLAYER_SEASON_FEATURES_PATH}. "
            "Run python scripts/01d_build_fbref_player_season_features.py first."
        )

    raw = pd.read_csv(FBREF_PLAYER_SEASON_FEATURES_PATH)
    players, feature_matrix, feature_columns = prepare_fbref_clustering_data(
        raw,
        min_minutes=args.min_minutes,
        exclude_goalkeepers=args.exclude_goalkeepers,
    )
    feature_groups = get_fbref_feature_groups(feature_columns)
    missing_groups = missing_advanced_feature_groups(feature_columns)
    save_feature_group_table(feature_groups)
    scaled, _ = scale_fbref_features(feature_matrix)
    methods = [method.strip() for method in args.methods.split(",") if method.strip()]

    results, labels_by_key = run_experiments(
        players,
        feature_matrix,
        scaled,
        feature_columns,
        methods,
        args,
    )
    results.to_csv(RESULTS_PATH, index=False)
    warn_if_many_tiny_clusters(results)

    best = choose_best_result(results)
    best_players, best_matrix = build_best_clusters(
        players,
        feature_matrix,
        feature_columns,
        best,
        labels_by_key,
        args,
    )
    zscores = calculate_feature_zscores(best_players, best_matrix, feature_columns)
    summary, top_players = summarize_fbref_clusters(best_players, zscores)
    summary.to_csv(BEST_SUMMARY_PATH, index=False)
    top_players.to_csv(BEST_TOP_PLAYERS_PATH, index=False)
    zscores.to_csv(BEST_ZSCORES_PATH, index=False)

    save_figures(results, best_players, best_matrix, zscores)

    print("FBref clustering comparison complete.\n")
    print(f"Rows before filtering: {len(raw)}")
    print(f"Rows after filtering: {len(players)}")
    print(f"Unique players after filtering: {players['player'].nunique() if 'player' in players.columns else 'unknown'}")
    print(f"Feature count: {len(feature_columns)}")
    print("Feature groups represented:")
    for group, columns in feature_groups.items():
        print(f"- {group}: {len(columns)}")
    if missing_groups:
        print(f"Warning: missing advanced feature groups: {', '.join(missing_groups)}")
    print(
        "Best setup: "
        f"{best['mode']} {best['method']} k={int(best['k'])} "
        f"role_group={best['role_group']} silhouette={best['silhouette_score']:.4f} "
        f"stability_ari={best['stability_ari'] if pd.notna(best['stability_ari']) else 'n/a'}"
    )
    print(f"Saved: {RESULTS_PATH}")
    print(f"Saved: {BEST_SUMMARY_PATH}")
    print(f"Saved: {BEST_TOP_PLAYERS_PATH}")
    print(f"Saved: {BEST_ZSCORES_PATH}")


def save_feature_group_table(feature_groups: dict[str, list[str]]) -> None:
    rows = []
    for group, columns in feature_groups.items():
        for column in columns:
            rows.append({"feature_group": group, "feature": column})
        if not columns:
            rows.append({"feature_group": group, "feature": ""})
    pd.DataFrame(rows).to_csv(LATEST_TABLES_DIR / "fbref_clustering_feature_groups.csv", index=False)


def run_experiments(
    players: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    scaled: np.ndarray,
    feature_columns: list[str],
    methods: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[tuple, np.ndarray]]:
    rows = []
    labels_by_key = {}
    rng = np.random.default_rng(42)

    for method in methods:
        exp_scaled, exp_players_index = maybe_sample_for_method(
            scaled, method, args.max_agglomerative_rows, rng
        )
        for k in range(args.flat_k_min, min(args.flat_k_max, len(exp_scaled) - 1) + 1):
            labels = fit_predict_method(exp_scaled, method, k)
            stability = estimate_seed_stability(exp_scaled, method, k)
            row = evaluate_clustering(
                exp_scaled,
                labels,
                method=method,
                mode="flat",
                role_group="all",
                k=k,
                feature_count=len(feature_columns),
                stability_ari=stability,
            )
            if exp_players_index is not None:
                row["sampled_rows_for_method"] = len(exp_scaled)
            rows.append(row)
            labels_by_key[("flat", "all", method, k)] = labels

    for role_group, group in players.groupby("role_group"):
        group_index = group.index.to_numpy()
        group_scaled = scaled[group_index]
        if len(group_scaled) < args.role_k_min + 1:
            continue
        for method in methods:
            exp_scaled, sample_positions = maybe_sample_for_method(
                group_scaled, method, args.max_agglomerative_rows, rng
            )
            max_k = min(args.role_k_max, len(exp_scaled) - 1)
            for k in range(args.role_k_min, max_k + 1):
                labels = fit_predict_method(exp_scaled, method, k)
                stability = estimate_seed_stability(exp_scaled, method, k)
                row = evaluate_clustering(
                    exp_scaled,
                    labels,
                    method=method,
                    mode="position_aware",
                    role_group=role_group,
                    k=k,
                    feature_count=len(feature_columns),
                    stability_ari=stability,
                )
                if sample_positions is not None:
                    row["sampled_rows_for_method"] = len(exp_scaled)
                rows.append(row)
                labels_by_key[("position_aware", role_group, method, k)] = labels

    return pd.DataFrame(rows), labels_by_key


def maybe_sample_for_method(
    scaled: np.ndarray,
    method: str,
    max_rows: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
    if method != "agglomerative" or len(scaled) <= max_rows:
        return scaled, None
    indices = np.sort(rng.choice(len(scaled), size=max_rows, replace=False))
    return scaled[indices], indices


def build_best_clusters(
    players: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    feature_columns: list[str],
    best: pd.Series,
    labels_by_key: dict[tuple, np.ndarray],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mode = str(best["mode"])
    method = str(best["method"])
    k = int(best["k"])
    role_group = str(best["role_group"])

    if mode == "flat":
        best_players = players.copy()
        best_matrix = feature_matrix.copy()
        scaled, _ = scale_fbref_features(best_matrix)
        if method == "agglomerative" and len(best_players) > args.max_agglomerative_rows:
            best_players = best_players.sample(args.max_agglomerative_rows, random_state=42).sort_index()
            best_matrix = feature_matrix.loc[best_players.index].reset_index(drop=True)
            best_players = best_players.reset_index(drop=True)
            scaled, _ = scale_fbref_features(best_matrix)
        labels = fit_predict_method(scaled, method, k)
        best_players["cluster"] = [f"fbref_{label}" for label in labels]
        return best_players.reset_index(drop=True), best_matrix.reset_index(drop=True)

    group_players = players[players["role_group"] == role_group].copy()
    best_matrix = feature_matrix.loc[group_players.index].reset_index(drop=True)
    group_players = group_players.reset_index(drop=True)
    scaled, _ = scale_fbref_features(best_matrix)
    if method == "agglomerative" and len(group_players) > args.max_agglomerative_rows:
        group_players = group_players.sample(args.max_agglomerative_rows, random_state=42).sort_index()
        best_matrix = best_matrix.loc[group_players.index].reset_index(drop=True)
        group_players = group_players.reset_index(drop=True)
        scaled, _ = scale_fbref_features(best_matrix)
    labels = fit_predict_method(scaled, method, k)
    group_players["cluster"] = [f"{role_group}_{label}" for label in labels]
    return group_players, best_matrix


def save_figures(
    results: pd.DataFrame,
    players: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    zscores: pd.DataFrame,
) -> None:
    plot_metric_comparison(results, LATEST_FIGURES_DIR / "fbref_clustering_metric_comparison.png")
    plot_pca_scatter(players, feature_matrix, LATEST_FIGURES_DIR / "fbref_best_cluster_pca_scatter.png")
    plot_heatmap(zscores, LATEST_FIGURES_DIR / "fbref_best_cluster_heatmap.png")


def plot_metric_comparison(results: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(11, 7))
    for (method, mode), group in results.groupby(["method", "mode"]):
        best_by_k = group.groupby("k")["silhouette_score"].max().reset_index()
        axis.plot(best_by_k["k"], best_by_k["silhouette_score"], marker="o", linewidth=1.2, label=f"{method}-{mode}")
    axis.set_title("FBref Clustering Silhouette Comparison")
    axis.set_xlabel("k")
    axis.set_ylabel("Silhouette score")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_pca_scatter(players: pd.DataFrame, feature_matrix: pd.DataFrame, path: Path) -> None:
    scaled, _ = scale_fbref_features(feature_matrix)
    coords = PCA(n_components=2, random_state=42).fit_transform(scaled)
    codes, uniques = pd.factorize(players["cluster"].astype(str))
    fig, axis = plt.subplots(figsize=(10, 7))
    scatter = axis.scatter(coords[:, 0], coords[:, 1], c=codes, cmap="tab20", s=14, alpha=0.75)
    axis.set_title("FBref Best Cluster PCA Scatter")
    axis.set_xlabel("PCA 1")
    axis.set_ylabel("PCA 2")
    handles, _ = scatter.legend_elements(num=min(20, len(uniques)))
    axis.legend(handles, uniques[: len(handles)], title="Cluster", fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_heatmap(zscores: pd.DataFrame, path: Path) -> None:
    top_features = (
        zscores.assign(abs_z=lambda df: df["z_score"].abs())
        .sort_values("abs_z", ascending=False)
        .drop_duplicates("feature")
        .head(35)["feature"]
        .tolist()
    )
    pivot = (
        zscores[zscores["feature"].isin(top_features)]
        .pivot(index="feature", columns="cluster", values="z_score")
        .loc[top_features]
    )
    fig, axis = plt.subplots(figsize=(max(10, 0.45 * len(pivot.columns)), 10))
    image = axis.imshow(pivot.values, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto")
    axis.set_xticks(range(len(pivot.columns)))
    axis.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=7)
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels(pivot.index, fontsize=8)
    axis.set_title("FBref Best Cluster Feature Z-Scores")
    fig.colorbar(image, ax=axis, label="z-score")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
