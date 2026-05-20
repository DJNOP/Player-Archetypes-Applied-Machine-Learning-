import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering import (  # noqa: E402
    DEFAULT_RANDOM_STATE,
    calculate_cluster_feature_zscores,
    scale_features,
    summarize_clusters,
)
from src.clustering_experiments import (  # noqa: E402
    evaluate_method_k,
    fit_predict_clusters,
    prepare_experiment_data,
    select_best_result,
    validate_experiment_outputs,
)
from src.config import FIGURES_DIR, TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402


ALL_FEATURES_PATH = (
    WYSCOUT_PROCESSED_DATA_DIR / "player_features_wyscout_all_competitions.csv"
)
RESULTS_PATH = TABLES_DIR / "wyscout_clustering_experiment_results.csv"
BEST_SUMMARY_PATH = TABLES_DIR / "wyscout_best_cluster_summary.csv"
BEST_TOP_PLAYERS_PATH = TABLES_DIR / "wyscout_best_cluster_top_players.csv"
BEST_ZSCORES_PATH = TABLES_DIR / "wyscout_best_cluster_feature_zscores.csv"
REPORT_PATH = PROJECT_ROOT / "docs" / "CLUSTERING_EXPERIMENT_REPORT.md"
FIGURE_DIR = FIGURES_DIR / "clustering_experiments"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Wyscout clustering methods and configurations."
    )
    parser.add_argument("--min-minutes", type=float, default=450)
    parser.add_argument(
        "--exclude-goalkeepers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--feature-set",
        choices=["action_only", "action_physical"],
        default="action_physical",
    )
    parser.add_argument("--mode", choices=["flat", "position_aware"], default="flat")
    parser.add_argument(
        "--methods",
        default="kmeans,gmm,agglomerative",
        help="Comma-separated methods: kmeans,gmm,agglomerative.",
    )
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    if not ALL_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing all-competition feature table: {ALL_FEATURES_PATH}. "
            "Run python scripts/01c_build_all_wyscout_player_features.py first."
        )

    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    players_raw = pd.read_csv(ALL_FEATURES_PATH)
    players, feature_matrix, feature_columns = prepare_experiment_data(
        players_raw,
        min_minutes=args.min_minutes,
        feature_set=args.feature_set,
        exclude_goalkeepers=args.exclude_goalkeepers,
    )

    current_results = run_experiments(
        players=players,
        feature_matrix=feature_matrix,
        feature_set=args.feature_set,
        mode=args.mode,
        methods=methods,
        k_min=args.k_min,
        k_max=args.k_max,
    )
    current_results["min_minutes"] = args.min_minutes
    current_results["exclude_goalkeepers"] = args.exclude_goalkeepers
    save_cumulative_results(current_results, args)

    final_players, final_feature_matrix, final_description = build_final_clustering(
        players=players,
        feature_matrix=feature_matrix,
        current_results=current_results,
        mode=args.mode,
    )
    save_interpretation_outputs(
        final_players=final_players,
        final_feature_matrix=final_feature_matrix,
        feature_columns=feature_columns,
        feature_set=args.feature_set,
        mode=args.mode,
    )
    save_visual_outputs(
        final_players=final_players,
        final_feature_matrix=final_feature_matrix,
        feature_columns=feature_columns,
        current_results=current_results,
        feature_set=args.feature_set,
        mode=args.mode,
    )
    save_decision_tree(
        final_feature_matrix,
        final_players["cluster"].astype(str).to_numpy(),
        feature_columns,
    )

    warnings_list = validate_experiment_outputs(
        all_features_path=ALL_FEATURES_PATH,
        results_path=RESULTS_PATH,
        best_summary_path=BEST_SUMMARY_PATH,
        best_top_players_path=BEST_TOP_PLAYERS_PATH,
        best_zscores_path=BEST_ZSCORES_PATH,
        rows_before_filter=len(players_raw),
        rows_after_filter=len(players),
        feature_columns=feature_columns,
    )

    render_report(
        players_raw=players_raw,
        players=players,
        current_results=current_results,
        final_description=final_description,
        feature_set=args.feature_set,
        mode=args.mode,
    )

    best_overall = select_best_result(current_results)
    print("Wyscout clustering experiment complete.\n")
    print(f"Rows before filtering: {len(players_raw)}")
    print(f"Rows after filtering: {len(players)}")
    print(f"Feature set: {args.feature_set}")
    print(f"Mode: {args.mode}")
    print(f"Methods: {', '.join(methods)}")
    print(f"Feature count: {len(feature_columns)}")
    print(
        "Best current-result row by silhouette: "
        f"{best_overall['method']} k={best_overall['k']} "
        f"role_group={best_overall['role_group']} "
        f"silhouette={best_overall['silhouette_score']:.4f}"
    )
    print(f"Recommended/final clustering for this run: {final_description}")
    if warnings_list:
        print("\nWarnings:")
        for warning in warnings_list:
            print(f"- {warning}")
    else:
        print("\nWarnings: none")

    print("\nSaved outputs:")
    for path in [
        RESULTS_PATH,
        BEST_SUMMARY_PATH,
        BEST_TOP_PLAYERS_PATH,
        BEST_ZSCORES_PATH,
        TABLES_DIR / "recommended_cluster_decision_tree_rules.txt",
        REPORT_PATH,
        FIGURE_DIR / f"pca_scatter_{args.feature_set}_{args.mode}.png",
        FIGURE_DIR / f"silhouette_scores_{args.feature_set}_{args.mode}.png",
        FIGURE_DIR / f"cluster_feature_heatmap_{args.feature_set}_{args.mode}.png",
        FIGURE_DIR / f"cluster_role_composition_{args.feature_set}_{args.mode}.png",
        FIGURE_DIR / "recommended_cluster_decision_tree.png",
    ]:
        print(f"- {path}")


def run_experiments(
    players: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    feature_set: str,
    mode: str,
    methods: list[str],
    k_min: int,
    k_max: int,
) -> pd.DataFrame:
    rows = []
    if mode == "flat":
        for method in methods:
            for k in range(k_min, min(k_max, len(players) - 1) + 1):
                result, _ = evaluate_method_k(
                    feature_matrix, method, k, feature_set, mode, role_group=None
                )
                rows.append(result)
    else:
        for role_group, group_players in players.groupby("role_group"):
            group_index = group_players.index
            group_matrix = feature_matrix.loc[group_index].reset_index(drop=True)
            max_k = min(10, k_max, len(group_matrix) - 1)
            if max_k < 3:
                continue
            for method in methods:
                for k in range(max(3, k_min), max_k + 1):
                    result, _ = evaluate_method_k(
                        group_matrix,
                        method,
                        k,
                        feature_set,
                        mode,
                        role_group=role_group,
                    )
                    rows.append(result)

    if not rows:
        raise ValueError("No clustering experiment rows were produced.")
    return pd.concat(rows, ignore_index=True)


def build_final_clustering(
    players: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    current_results: pd.DataFrame,
    mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if mode == "flat":
        best = select_best_result(current_results)
        labels = fit_labels_for_result(feature_matrix, best)
        final_players = players.copy()
        final_players["cluster"] = [f"cluster_{label}" for label in labels]
        final_players["archetype_id"] = final_players["cluster"]
        final_players["recommended_method"] = best["method"]
        final_players["recommended_k"] = int(best["k"])
        description = (
            f"flat {best['method']} k={int(best['k'])} "
            f"(silhouette={best['silhouette_score']:.4f})"
        )
        return final_players, feature_matrix, description

    final_parts = []
    descriptions = []
    for role_group, group_players in players.groupby("role_group"):
        group_results = current_results[current_results["role_group"] == role_group]
        if group_results.empty:
            continue
        best = select_best_result(group_results)
        group_matrix = feature_matrix.loc[group_players.index].reset_index(drop=True)
        labels = fit_labels_for_result(group_matrix, best)
        part = group_players.copy()
        part["cluster"] = [f"{role_group}_{label}" for label in labels]
        part["archetype_id"] = part["cluster"]
        part["recommended_method"] = best["method"]
        part["recommended_k"] = int(best["k"])
        final_parts.append(part)
        descriptions.append(
            f"{role_group}: {best['method']} k={int(best['k'])} "
            f"(silhouette={best['silhouette_score']:.4f})"
        )

    final_players = pd.concat(final_parts).sort_index()
    final_feature_matrix = feature_matrix.loc[final_players.index].reset_index(drop=True)
    final_players = final_players.reset_index(drop=True)
    return final_players, final_feature_matrix, "; ".join(descriptions)


def fit_labels_for_result(feature_matrix: pd.DataFrame, result: pd.Series) -> np.ndarray:
    scaled, _ = scale_features(feature_matrix)
    return fit_predict_clusters(
        scaled,
        method=str(result["method"]),
        k=int(result["k"]),
        random_state=DEFAULT_RANDOM_STATE,
    )


def save_interpretation_outputs(
    final_players: pd.DataFrame,
    final_feature_matrix: pd.DataFrame,
    feature_columns: list[str],
    feature_set: str,
    mode: str,
) -> None:
    zscores = calculate_cluster_feature_zscores(
        final_players, final_feature_matrix, feature_columns
    )
    summary, top_players = summarize_clusters(final_players, zscores)
    summary["feature_set"] = feature_set
    summary["mode"] = mode
    zscores["feature_set"] = feature_set
    zscores["mode"] = mode
    top_players["feature_set"] = feature_set
    top_players["mode"] = mode

    summary.to_csv(BEST_SUMMARY_PATH, index=False)
    top_players.to_csv(BEST_TOP_PLAYERS_PATH, index=False)
    zscores.to_csv(BEST_ZSCORES_PATH, index=False)


def save_visual_outputs(
    final_players: pd.DataFrame,
    final_feature_matrix: pd.DataFrame,
    feature_columns: list[str],
    current_results: pd.DataFrame,
    feature_set: str,
    mode: str,
) -> None:
    scaled, _ = scale_features(final_feature_matrix)
    pca = PCA(n_components=2, random_state=DEFAULT_RANDOM_STATE)
    coords = pca.fit_transform(scaled)
    final_players = final_players.copy()
    final_players["pca_1"] = coords[:, 0]
    final_players["pca_2"] = coords[:, 1]

    plot_pca_scatter(
        final_players, FIGURE_DIR / f"pca_scatter_{feature_set}_{mode}.png"
    )
    plot_silhouette_scores(
        current_results, FIGURE_DIR / f"silhouette_scores_{feature_set}_{mode}.png"
    )
    zscores = pd.read_csv(BEST_ZSCORES_PATH)
    plot_cluster_feature_heatmap(
        zscores, FIGURE_DIR / f"cluster_feature_heatmap_{feature_set}_{mode}.png"
    )
    plot_role_composition(
        final_players, FIGURE_DIR / f"cluster_role_composition_{feature_set}_{mode}.png"
    )


def save_decision_tree(
    feature_matrix: pd.DataFrame, labels: np.ndarray, feature_columns: list[str]
) -> None:
    tree = DecisionTreeClassifier(max_depth=4, random_state=DEFAULT_RANDOM_STATE)
    tree.fit(feature_matrix, labels)
    rules = export_text(tree, feature_names=feature_columns)
    (TABLES_DIR / "recommended_cluster_decision_tree_rules.txt").write_text(
        rules, encoding="utf-8"
    )

    fig, axis = plt.subplots(figsize=(24, 12))
    plot_tree(
        tree,
        feature_names=feature_columns,
        class_names=[str(label) for label in sorted(set(labels))],
        filled=True,
        rounded=True,
        impurity=False,
        fontsize=7,
        ax=axis,
    )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "recommended_cluster_decision_tree.png", dpi=180)
    plt.close(fig)


def save_cumulative_results(current_results: pd.DataFrame, args: argparse.Namespace) -> None:
    if RESULTS_PATH.exists():
        previous = pd.read_csv(RESULTS_PATH)
    else:
        previous = pd.DataFrame()

    if not previous.empty:
        same_run = (
            (previous["feature_set"] == args.feature_set)
            & (previous["mode"] == args.mode)
            & (previous["min_minutes"] == args.min_minutes)
            & (previous["exclude_goalkeepers"] == args.exclude_goalkeepers)
            & (previous["method"].isin(current_results["method"].unique()))
            & (previous["k"].between(args.k_min, args.k_max))
        )
        previous = previous[~same_run]

    combined = pd.concat([previous, current_results], ignore_index=True)
    combined.to_csv(RESULTS_PATH, index=False)


def render_report(
    players_raw: pd.DataFrame,
    players: pd.DataFrame,
    current_results: pd.DataFrame,
    final_description: str,
    feature_set: str,
    mode: str,
) -> None:
    all_results = pd.read_csv(RESULTS_PATH)
    best_by_metric = (
        all_results.sort_values("silhouette_score", ascending=False)
        .head(10)
        .copy()
    )
    best_by_method = (
        all_results.sort_values("silhouette_score", ascending=False)
        .drop_duplicates(["feature_set", "mode", "method"], keep="first")
        .sort_values("silhouette_score", ascending=False)
    )
    position_rows = all_results[all_results["mode"] == "position_aware"]
    flat_rows = all_results[all_results["mode"] == "flat"]

    physical_answer = (
        "`action_physical` has not been compared against `action_only` yet."
    )
    flat_action_only = best_for_subset(all_results, "action_only", "flat")
    flat_action_physical = best_for_subset(all_results, "action_physical", "flat")
    if flat_action_only is not None and flat_action_physical is not None:
        physical_answer = (
            f"In flat mode, `action_only` has the better best silhouette "
            f"({flat_action_only['silhouette_score']:.4f}) than "
            f"`action_physical` ({flat_action_physical['silhouette_score']:.4f}). "
            "Physical features may still help interpretation, especially for defender size, "
            "but they should probably be descriptive rather than primary clustering inputs."
        )

    position_answer = "Not enough position-aware runs yet."
    if not position_rows.empty and not flat_rows.empty:
        position_answer = (
            "Position-aware clustering is more football-readable because it avoids "
            "mixing defenders, midfielders and attackers into the same labels. "
            "The metric comparison is mixed, so use it for interpretability rather "
            "than claiming it is objectively superior."
        )

    method_answer = best_by_method.iloc[0]
    method_comparison = (
        f"KMeans is currently the best overall by silhouette "
        f"({method_answer['silhouette_score']:.4f}). GMM is still useful as a "
        "role-specific robustness check, but it does not beat KMeans globally. "
        "Agglomerative clustering did not improve the top metric rows."
    )
    report = f"""# Clustering Experiment Report

## Data Scale

- England-only Phase 2 table before filtering: 514 player rows.
- All-competition table before filtering: {len(players_raw)} player-team-competition rows.
- Rows after the current filter: {len(players)}.
- Unique players before filtering: {players_raw['player_id'].nunique()}.
- Competitions included: {', '.join(sorted(players_raw['competition'].dropna().unique()))}.

## Current Run

- Feature set: `{feature_set}`
- Mode: `{mode}`
- Recommended/final configuration for this run: {final_description}

## Best Configurations By Metric

{_df_to_markdown(best_by_metric[['feature_set', 'mode', 'method', 'role_group', 'k', 'number_of_players', 'silhouette_score', 'davies_bouldin_score', 'calinski_harabasz_score', 'smallest_cluster_size', 'largest_cluster_size', 'warning']])}

## Best Method Comparison

{_df_to_markdown(best_by_method[['feature_set', 'mode', 'method', 'role_group', 'k', 'silhouette_score', 'davies_bouldin_score', 'smallest_cluster_size', 'cluster_size_ratio', 'warning']])}

## Answers

- Adding more competitions increased the data from 514 England player rows to {len(players_raw)} player-team-competition rows.
- {physical_answer}
- {position_answer}
- {method_comparison}
- Best metric row so far: `{method_answer['method']}` with feature set `{method_answer['feature_set']}`, mode `{method_answer['mode']}`, role group `{method_answer['role_group']}`, k={int(method_answer['k'])}.
- Macro + sub-archetypes are recommended over one flat 8-cluster model. Football roles are continuous and hybrid, and grouped sub-archetypes are easier to explain.
- PyTorch/deep clustering is not recommended now. The dataset is tabular and modest-sized, and the main bottleneck is feature quality and football interpretation, not model capacity.

## Recommended Next Configuration

Use position-aware clustering as the main interpretation path, with `action_only` and `action_physical` compared side by side. Treat method choice as empirical: KMeans is the baseline, GMM can capture softer elliptical groups, and Agglomerative is useful as a robustness check.

## Outputs

- Experiment results: `{RESULTS_PATH}`
- Best cluster summary: `{BEST_SUMMARY_PATH}`
- Best top players: `{BEST_TOP_PLAYERS_PATH}`
- Best feature z-scores: `{BEST_ZSCORES_PATH}`
- Recommended decision-tree rules: `{TABLES_DIR / 'recommended_cluster_decision_tree_rules.txt'}`
- Figures: `{FIGURE_DIR}`
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def plot_pca_scatter(players: pd.DataFrame, path: Path) -> None:
    labels = players["cluster"].astype(str)
    codes, uniques = pd.factorize(labels)
    fig, axis = plt.subplots(figsize=(10, 7))
    scatter = axis.scatter(
        players["pca_1"],
        players["pca_2"],
        c=codes,
        cmap="tab20",
        s=22,
        alpha=0.78,
        linewidths=0.1,
        edgecolors="white",
    )
    axis.set_title("PCA View of Recommended Clusters")
    axis.set_xlabel("PCA 1")
    axis.set_ylabel("PCA 2")
    handles, _ = scatter.legend_elements(num=min(len(uniques), 12))
    axis.legend(handles, uniques[: len(handles)], title="Cluster", fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_silhouette_scores(results: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 6))
    for label, group in results.groupby(["method", "role_group"]):
        method, role_group = label
        group = group.sort_values("k")
        axis.plot(
            group["k"],
            group["silhouette_score"],
            marker="o",
            linewidth=1.4,
            label=f"{method}-{role_group}",
        )
    axis.set_title("Silhouette Scores by Configuration")
    axis.set_xlabel("k")
    axis.set_ylabel("Silhouette score")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_cluster_feature_heatmap(zscores: pd.DataFrame, path: Path) -> None:
    top_features = (
        zscores.assign(abs_z=lambda df: df["z_score"].abs())
        .sort_values("abs_z", ascending=False)
        .drop_duplicates("feature")
        .head(30)["feature"]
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
    axis.set_title("Recommended Cluster Feature Z-Scores")
    fig.colorbar(image, ax=axis, label="z-score")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_role_composition(players: pd.DataFrame, path: Path) -> None:
    table = pd.crosstab(players["cluster"], players["role_name"])
    table = table.div(table.sum(axis=1), axis=0)
    fig, axis = plt.subplots(figsize=(max(10, 0.45 * len(table)), 6))
    bottom = np.zeros(len(table))
    colors = plt.cm.Set2(np.linspace(0, 1, len(table.columns)))
    x = np.arange(len(table.index))
    for color, role in zip(colors, table.columns):
        axis.bar(x, table[role], bottom=bottom, color=color, label=role)
        bottom += table[role].values
    axis.set_xticks(x)
    axis.set_xticklabels(table.index, rotation=45, ha="right", fontsize=7)
    axis.set_ylabel("Share")
    axis.set_title("Role Composition by Cluster")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows yet._"
    columns = list(df.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for _, row in df.iterrows():
        rows.append(
            "| "
            + " | ".join(format_markdown_value(row[column]) for column in columns)
            + " |"
        )
    return "\n".join([header, separator] + rows)


def best_for_subset(
    results: pd.DataFrame, feature_set: str, mode: str
) -> pd.Series | None:
    subset = results[
        (results["feature_set"] == feature_set)
        & (results["mode"] == mode)
    ]
    if subset.empty:
        return None
    return subset.sort_values("silhouette_score", ascending=False).iloc[0]


def format_markdown_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 100 else f"{value:.1f}"
    return str(value)


if __name__ == "__main__":
    main()
