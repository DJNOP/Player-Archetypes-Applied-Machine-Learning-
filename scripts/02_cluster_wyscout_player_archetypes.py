import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering import (  # noqa: E402
    DEFAULT_RANDOM_STATE,
    build_feature_missingness_table,
    build_feature_summary_table,
    calculate_cluster_feature_zscores,
    calculate_silhouette_scores,
    choose_k,
    prepare_clustering_data,
    run_kmeans,
    run_pca,
    scale_features,
    summarize_clusters,
    validate_archetype_output,
)
from src.config import (  # noqa: E402
    FIGURES_DIR,
    TABLES_DIR,
    WYSCOUT_PLAYER_FEATURES_PATH,
    WYSCOUT_PROCESSED_DATA_DIR,
)


ARCHETYPES_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_archetypes_wyscout.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cluster Wyscout players into football archetypes."
    )
    parser.add_argument(
        "--min-minutes",
        type=float,
        default=900,
        help="Minimum minutes required before clustering.",
    )
    parser.add_argument(
        "--feature-set",
        choices=["action_only", "action_physical"],
        default="action_physical",
        help="Feature set to use for clustering.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Number of KMeans clusters. Defaults to 8 unless silhouette clearly suggests otherwise.",
    )
    parser.add_argument(
        "--include-goalkeepers",
        action="store_true",
        help="Include goalkeepers. By default they are excluded.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    WYSCOUT_PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not WYSCOUT_PLAYER_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing Wyscout feature table: {WYSCOUT_PLAYER_FEATURES_PATH}. "
            "Run python scripts/01b_build_wyscout_player_features.py first."
        )

    player_features = pd.read_csv(WYSCOUT_PLAYER_FEATURES_PATH)
    players, feature_matrix, feature_columns = prepare_clustering_data(
        player_features,
        min_minutes=args.min_minutes,
        feature_set=args.feature_set,
        exclude_goalkeepers=not args.include_goalkeepers,
    )

    build_feature_missingness_table(feature_matrix).to_csv(
        TABLES_DIR / "wyscout_clustering_feature_missingness.csv", index=False
    )
    build_feature_summary_table(feature_matrix).to_csv(
        TABLES_DIR / "wyscout_clustering_feature_summary.csv", index=False
    )
    plot_feature_distributions(
        feature_matrix, FIGURES_DIR / "wyscout_feature_distributions.png"
    )

    scaled_features, scaler = scale_features(feature_matrix)
    pca_coordinates, pca_loadings, pca_explained = run_pca(
        scaled_features, feature_columns
    )
    pca_loadings.to_csv(TABLES_DIR / "wyscout_pca_loadings.csv", index=False)
    pca_explained.to_csv(
        TABLES_DIR / "wyscout_pca_explained_variance.csv", index=False
    )

    silhouette_scores = calculate_silhouette_scores(scaled_features, k_min=3, k_max=12)
    silhouette_scores.to_csv(TABLES_DIR / "wyscout_silhouette_scores.csv", index=False)
    plot_silhouette_scores(
        silhouette_scores, FIGURES_DIR / "wyscout_silhouette_scores.png"
    )

    chosen_k = choose_k(
        silhouette_scores,
        requested_k=args.k,
        preferred_k=8,
    )
    cluster_labels = run_kmeans(scaled_features, k=chosen_k)
    chosen_silhouette = float(
        silhouette_scores.loc[
            silhouette_scores["k"] == chosen_k, "silhouette_score"
        ].iloc[0]
    )

    clustered_players = players.copy()
    clustered_players["cluster"] = cluster_labels
    clustered_players["pca_1"] = pca_coordinates[:, 0]
    clustered_players["pca_2"] = pca_coordinates[:, 1]
    clustered_players["clustering_feature_set"] = args.feature_set
    clustered_players["clustering_min_minutes"] = args.min_minutes
    clustered_players["clustering_k"] = chosen_k
    clustered_players["clustering_silhouette_score"] = chosen_silhouette

    for column in feature_columns:
        clustered_players[f"cluster_feature__{column}"] = feature_matrix[column].values

    clustered_players.sort_values(["cluster", "minutes"], ascending=[True, False]).to_csv(
        ARCHETYPES_PATH, index=False
    )

    feature_zscores = calculate_cluster_feature_zscores(
        clustered_players, feature_matrix, feature_columns
    )
    feature_zscores.to_csv(
        TABLES_DIR / "wyscout_cluster_feature_zscores.csv", index=False
    )

    cluster_summary, top_players = summarize_clusters(
        clustered_players, feature_zscores
    )
    cluster_summary.to_csv(TABLES_DIR / "wyscout_cluster_summary.csv", index=False)
    top_players.to_csv(TABLES_DIR / "wyscout_cluster_top_players.csv", index=False)

    plot_pca_scatter(
        clustered_players, FIGURES_DIR / "wyscout_player_pca_scatter.png"
    )
    plot_cluster_feature_heatmap(
        feature_zscores, FIGURES_DIR / "wyscout_cluster_feature_heatmap.png"
    )
    plot_role_composition(
        clustered_players, FIGURES_DIR / "wyscout_cluster_role_composition.png"
    )
    train_and_save_decision_tree(
        feature_matrix,
        cluster_labels,
        feature_columns,
        FIGURES_DIR / "wyscout_cluster_decision_tree.png",
        TABLES_DIR / "wyscout_cluster_decision_tree_rules.txt",
    )

    validation_warnings = validate_archetype_output(ARCHETYPES_PATH)

    print("Wyscout clustering complete.\n")
    print(f"Input rows: {len(player_features)}")
    print(f"Players clustered: {len(clustered_players)}")
    print(f"Feature set: {args.feature_set}")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Chosen k: {chosen_k}")
    print(f"Silhouette score for chosen k: {chosen_silhouette:.4f}")
    if validation_warnings:
        print("\nWarnings:")
        for warning in validation_warnings:
            print(f"- {warning}")
    else:
        print("\nWarnings: none")

    print("\nCluster interpretation:")
    for _, row in cluster_summary.iterrows():
        print(
            f"- Cluster {row['cluster']} ({row['player_count']} players, "
            f"mostly {row['most_common_role_name']}): high "
            f"{row['top_high_zscore_features']}; low {row['top_low_zscore_features']}"
        )

    print("\nSaved outputs:")
    for path in [
        ARCHETYPES_PATH,
        TABLES_DIR / "wyscout_clustering_feature_missingness.csv",
        TABLES_DIR / "wyscout_clustering_feature_summary.csv",
        TABLES_DIR / "wyscout_pca_loadings.csv",
        TABLES_DIR / "wyscout_pca_explained_variance.csv",
        TABLES_DIR / "wyscout_silhouette_scores.csv",
        TABLES_DIR / "wyscout_cluster_summary.csv",
        TABLES_DIR / "wyscout_cluster_feature_zscores.csv",
        TABLES_DIR / "wyscout_cluster_top_players.csv",
        TABLES_DIR / "wyscout_cluster_decision_tree_rules.txt",
        FIGURES_DIR / "wyscout_feature_distributions.png",
        FIGURES_DIR / "wyscout_player_pca_scatter.png",
        FIGURES_DIR / "wyscout_silhouette_scores.png",
        FIGURES_DIR / "wyscout_cluster_feature_heatmap.png",
        FIGURES_DIR / "wyscout_cluster_role_composition.png",
        FIGURES_DIR / "wyscout_cluster_decision_tree.png",
    ]:
        print(f"- {path}")


def plot_feature_distributions(feature_matrix: pd.DataFrame, path: Path) -> None:
    variances = feature_matrix.var().sort_values(ascending=False)
    selected = list(variances.head(min(16, len(variances))).index)
    ncols = 4
    nrows = int(np.ceil(len(selected) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, max(4, nrows * 3)))
    axes = np.array(axes).reshape(-1)

    for axis, feature in zip(axes, selected):
        axis.hist(feature_matrix[feature], bins=24, color="#2f6f9f", alpha=0.85)
        axis.set_title(feature, fontsize=9)
        axis.tick_params(axis="both", labelsize=8)

    for axis in axes[len(selected) :]:
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_pca_scatter(clustered_players: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 7))
    scatter = axis.scatter(
        clustered_players["pca_1"],
        clustered_players["pca_2"],
        c=clustered_players["cluster"],
        cmap="tab10",
        s=38,
        alpha=0.82,
        linewidths=0.2,
        edgecolors="white",
    )
    axis.set_title("Wyscout Player Archetypes: PCA View")
    axis.set_xlabel("PCA 1")
    axis.set_ylabel("PCA 2")
    legend = axis.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    axis.add_artist(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_silhouette_scores(scores: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(scores["k"], scores["silhouette_score"], marker="o", color="#4c6f44")
    axis.set_title("KMeans Silhouette Scores")
    axis.set_xlabel("Number of clusters")
    axis.set_ylabel("Silhouette score")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_cluster_feature_heatmap(feature_zscores: pd.DataFrame, path: Path) -> None:
    top_features = (
        feature_zscores.assign(abs_z=lambda df: df["z_score"].abs())
        .sort_values("abs_z", ascending=False)
        .drop_duplicates("feature")
        .head(30)["feature"]
        .tolist()
    )
    heatmap_data = feature_zscores[feature_zscores["feature"].isin(top_features)]
    pivot = heatmap_data.pivot(index="feature", columns="cluster", values="z_score")
    pivot = pivot.loc[top_features]

    fig_height = max(7, 0.35 * len(pivot))
    fig, axis = plt.subplots(figsize=(10, fig_height))
    image = axis.imshow(pivot.values, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto")
    axis.set_xticks(range(len(pivot.columns)))
    axis.set_xticklabels(pivot.columns)
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels(pivot.index, fontsize=8)
    axis.set_xlabel("Cluster")
    axis.set_title("Cluster Feature Z-Scores")
    fig.colorbar(image, ax=axis, label="z-score")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_role_composition(clustered_players: pd.DataFrame, path: Path) -> None:
    if "role_name" not in clustered_players.columns:
        return

    table = pd.crosstab(clustered_players["cluster"], clustered_players["role_name"])
    table = table.div(table.sum(axis=1), axis=0)
    fig, axis = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(table))
    colors = plt.cm.Set2(np.linspace(0, 1, len(table.columns)))

    for color, role in zip(colors, table.columns):
        axis.bar(table.index.astype(str), table[role], bottom=bottom, label=role, color=color)
        bottom += table[role].values

    axis.set_title("Role Composition by Cluster")
    axis.set_xlabel("Cluster")
    axis.set_ylabel("Share of players")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def train_and_save_decision_tree(
    feature_matrix: pd.DataFrame,
    cluster_labels: np.ndarray,
    feature_columns: list[str],
    figure_path: Path,
    rules_path: Path,
) -> None:
    tree = DecisionTreeClassifier(max_depth=4, random_state=DEFAULT_RANDOM_STATE)
    tree.fit(feature_matrix, cluster_labels)

    rules = export_text(tree, feature_names=feature_columns)
    rules_path.write_text(rules, encoding="utf-8")

    fig, axis = plt.subplots(figsize=(22, 11))
    plot_tree(
        tree,
        feature_names=feature_columns,
        class_names=[str(label) for label in sorted(set(cluster_labels))],
        filled=True,
        rounded=True,
        impurity=False,
        fontsize=8,
        ax=axis,
    )
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

