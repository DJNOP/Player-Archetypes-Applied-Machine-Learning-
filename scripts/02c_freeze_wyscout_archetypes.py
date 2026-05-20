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
from src.clustering_experiments import prepare_experiment_data  # noqa: E402
from src.config import DOCS_DIR, FIGURES_DIR, TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.final_archetypes import (  # noqa: E402
    assign_sub_archetypes,
    build_label_suggestions,
    fit_macro_archetypes,
    validate_action_only_feature_columns,
    validate_final_archetypes,
)


ALL_FEATURES_PATH = (
    WYSCOUT_PROCESSED_DATA_DIR / "player_features_wyscout_all_competitions.csv"
)
MACRO_OUTPUT_PATH = (
    WYSCOUT_PROCESSED_DATA_DIR / "player_macro_archetypes_wyscout.csv"
)
FINAL_OUTPUT_PATH = (
    WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_wyscout.csv"
)
FIGURE_DIR = FIGURES_DIR / "final_archetypes"
PROFILE_DIR = DOCS_DIR / "archetype_profiles"

MIN_MINUTES = 450
MIN_PLAYERS_FOR_SUBCLUSTERING = 80
MIN_FINAL_SIZE = 15
FEATURE_SET = "action_only"


def main() -> None:
    WYSCOUT_PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)

    if not ALL_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing all-competition Wyscout features: {ALL_FEATURES_PATH}. "
            "Run python scripts/01c_build_all_wyscout_player_features.py first."
        )

    players_raw = pd.read_csv(ALL_FEATURES_PATH)
    players, feature_matrix, feature_columns = prepare_experiment_data(
        players_raw,
        min_minutes=MIN_MINUTES,
        feature_set=FEATURE_SET,
        exclude_goalkeepers=True,
    )
    validate_action_only_feature_columns(feature_columns)

    macro_players = fit_macro_archetypes(players, feature_matrix)
    macro_players_for_summary, macro_feature_matrix = align_players_and_features(
        macro_players, feature_matrix
    )
    save_macro_outputs(macro_players_for_summary, macro_feature_matrix, feature_columns)

    final_players, subcluster_selection, warnings_list = assign_sub_archetypes(
        macro_players,
        feature_matrix,
        min_players_for_subclustering=MIN_PLAYERS_FOR_SUBCLUSTERING,
        min_final_size=MIN_FINAL_SIZE,
    )
    final_players_for_summary, final_feature_matrix = align_players_and_features(
        final_players, feature_matrix
    )
    label_suggestions = save_final_outputs(
        final_players_for_summary,
        final_feature_matrix,
        feature_columns,
        subcluster_selection,
    )
    final_players_for_summary = final_players_for_summary.merge(
        label_suggestions[["final_archetype_id", "suggested_label"]],
        on="final_archetype_id",
        how="left",
    )
    final_players_for_summary = add_pca_coordinates(final_players_for_summary, final_feature_matrix)
    final_players_for_summary.to_csv(FINAL_OUTPUT_PATH, index=False)

    save_figures(final_players_for_summary, final_feature_matrix, feature_columns)
    save_archetype_profiles(final_players_for_summary, label_suggestions)
    save_role_decision_trees(final_players_for_summary, final_feature_matrix, feature_columns)
    warnings_list.extend(validate_final_archetypes(FINAL_OUTPUT_PATH, feature_columns))

    final_sizes = final_players_for_summary["final_archetype_id"].value_counts()
    labels_for_print = label_suggestions[
        ["final_archetype_id", "suggested_label", "number_of_players"]
    ].sort_values("final_archetype_id")

    print("Final Wyscout archetype freeze complete.\n")
    print(f"Rows before filtering: {len(players_raw)}")
    print(f"Players used: {len(final_players_for_summary)}")
    print(f"Feature set: {FEATURE_SET}")
    print(f"Minimum minutes: {MIN_MINUTES}")
    print(f"Macro archetypes: {macro_players['macro_archetype_id'].nunique()}")
    print(f"Final archetypes: {final_players_for_summary['final_archetype_id'].nunique()}")
    print(f"Smallest final archetype size: {int(final_sizes.min())}")
    print(f"Largest final archetype size: {int(final_sizes.max())}")
    print("\nSuggested labels:")
    for _, row in labels_for_print.iterrows():
        print(
            f"- {row['final_archetype_id']}: {row['suggested_label']} "
            f"({int(row['number_of_players'])} players)"
        )

    if warnings_list:
        print("\nWarnings:")
        for warning in warnings_list:
            print(f"- {warning}")
    else:
        print("\nWarnings: none")

    print("\nSaved outputs:")
    for path in output_paths():
        print(f"- {path}")


def align_players_and_features(
    players: pd.DataFrame, feature_matrix: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    aligned_features = feature_matrix.loc[players.index].reset_index(drop=True)
    aligned_players = players.reset_index(drop=True)
    return aligned_players, aligned_features


def save_macro_outputs(
    macro_players: pd.DataFrame,
    macro_feature_matrix: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    macro_output = macro_players.copy()
    macro_output["cluster"] = macro_output["macro_archetype_id"]
    macro_output.to_csv(MACRO_OUTPUT_PATH, index=False)

    zscores = calculate_cluster_feature_zscores(
        macro_output, macro_feature_matrix, feature_columns
    )
    summary, top_players = summarize_clusters(macro_output, zscores)
    summary = summary.rename(columns={"cluster": "macro_archetype_id"})
    top_players = top_players.rename(columns={"cluster": "macro_archetype_id"})
    zscores = zscores.rename(columns={"cluster": "macro_archetype_id"})

    summary.to_csv(TABLES_DIR / "final_macro_archetype_summary.csv", index=False)
    top_players.to_csv(TABLES_DIR / "final_macro_archetype_top_players.csv", index=False)
    zscores.to_csv(TABLES_DIR / "final_macro_archetype_feature_zscores.csv", index=False)


def save_final_outputs(
    final_players: pd.DataFrame,
    final_feature_matrix: pd.DataFrame,
    feature_columns: list[str],
    subcluster_selection: pd.DataFrame,
) -> pd.DataFrame:
    final_output = final_players.copy()
    final_output["cluster"] = final_output["final_archetype_id"]
    zscores = calculate_cluster_feature_zscores(
        final_output, final_feature_matrix, feature_columns
    )
    summary, top_players = summarize_clusters(final_output, zscores)
    summary = summary.rename(columns={"cluster": "final_archetype_id"})
    top_players = top_players.rename(columns={"cluster": "final_archetype_id"})

    label_suggestions = build_label_suggestions(final_players, zscores)
    summary = summary.merge(
        label_suggestions[["final_archetype_id", "suggested_label"]],
        on="final_archetype_id",
        how="left",
    )
    top_players = top_players.merge(
        label_suggestions[["final_archetype_id", "suggested_label"]],
        on="final_archetype_id",
        how="left",
    )
    zscores = zscores.rename(columns={"cluster": "final_archetype_id"})

    subcluster_selection.to_csv(TABLES_DIR / "final_subcluster_selection.csv", index=False)
    summary.to_csv(TABLES_DIR / "final_archetype_summary.csv", index=False)
    top_players.to_csv(TABLES_DIR / "final_archetype_top_players.csv", index=False)
    zscores.to_csv(TABLES_DIR / "final_archetype_feature_zscores.csv", index=False)
    label_suggestions.to_csv(TABLES_DIR / "archetype_label_suggestions.csv", index=False)
    label_suggestions.to_csv(DOCS_DIR / "ARCHETYPE_LABELS_TO_REVIEW.csv", index=False)
    return label_suggestions


def add_pca_coordinates(
    players: pd.DataFrame, feature_matrix: pd.DataFrame
) -> pd.DataFrame:
    scaled, _ = scale_features(feature_matrix)
    pca = PCA(n_components=2, random_state=DEFAULT_RANDOM_STATE)
    coords = pca.fit_transform(scaled)
    result = players.copy()
    result["pca_1"] = coords[:, 0]
    result["pca_2"] = coords[:, 1]
    return result


def save_figures(
    final_players: pd.DataFrame,
    final_feature_matrix: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    plot_pca_scatter(
        final_players,
        FIGURE_DIR / "final_archetype_pca_scatter.png",
    )
    zscores = pd.read_csv(TABLES_DIR / "final_archetype_feature_zscores.csv")
    plot_feature_heatmap(
        zscores,
        FIGURE_DIR / "final_archetype_feature_heatmap.png",
    )
    plot_role_composition(
        final_players,
        FIGURE_DIR / "final_archetype_role_composition.png",
    )
    plot_physical_profile(
        final_players,
        FIGURE_DIR / "final_archetype_physical_profile.png",
    )


def plot_pca_scatter(players: pd.DataFrame, path: Path) -> None:
    labels = players["final_archetype_id"].astype(str)
    codes, uniques = pd.factorize(labels)
    fig, axis = plt.subplots(figsize=(12, 8))
    scatter = axis.scatter(
        players["pca_1"],
        players["pca_2"],
        c=codes,
        cmap="tab20",
        s=20,
        alpha=0.78,
        linewidths=0.1,
        edgecolors="white",
    )
    axis.set_title("Final Wyscout Archetypes: PCA View")
    axis.set_xlabel("PCA 1")
    axis.set_ylabel("PCA 2")
    handles, _ = scatter.legend_elements(num=min(len(uniques), 20))
    axis.legend(
        handles,
        uniques[: len(handles)],
        title="Archetype",
        fontsize=6,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_feature_heatmap(zscores: pd.DataFrame, path: Path) -> None:
    top_features = (
        zscores.assign(abs_z=lambda df: df["z_score"].abs())
        .sort_values("abs_z", ascending=False)
        .drop_duplicates("feature")
        .head(35)["feature"]
        .tolist()
    )
    pivot = (
        zscores[zscores["feature"].isin(top_features)]
        .pivot(index="feature", columns="final_archetype_id", values="z_score")
        .loc[top_features]
    )
    fig, axis = plt.subplots(figsize=(max(11, 0.42 * len(pivot.columns)), 10))
    image = axis.imshow(pivot.values, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto")
    axis.set_xticks(range(len(pivot.columns)))
    axis.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=6)
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels(pivot.index, fontsize=8)
    axis.set_title("Final Archetype Feature Z-Scores")
    fig.colorbar(image, ax=axis, label="z-score")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_role_composition(players: pd.DataFrame, path: Path) -> None:
    table = pd.crosstab(players["final_archetype_id"], players["role_name"])
    table = table.div(table.sum(axis=1), axis=0)
    fig, axis = plt.subplots(figsize=(max(11, 0.45 * len(table)), 6))
    bottom = np.zeros(len(table))
    colors = plt.cm.Set2(np.linspace(0, 1, len(table.columns)))
    x = np.arange(len(table.index))
    for color, role in zip(colors, table.columns):
        axis.bar(x, table[role], bottom=bottom, color=color, label=role)
        bottom += table[role].values
    axis.set_xticks(x)
    axis.set_xticklabels(table.index, rotation=45, ha="right", fontsize=6)
    axis.set_ylabel("Share")
    axis.set_title("Final Archetype Role Composition")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_physical_profile(players: pd.DataFrame, path: Path) -> None:
    summary = (
        players.groupby(["final_archetype_id", "macro_role_group"])
        .agg(
            player_count=("player_id", "size"),
            average_height=("height", "mean"),
            average_weight=("weight", "mean"),
            average_age=("age_at_competition_midpoint", "mean"),
        )
        .reset_index()
    )
    role_colors = {"attacker": "#d95f02", "midfielder": "#1b9e77", "defender": "#7570b3"}
    fig, axis = plt.subplots(figsize=(10, 7))
    for role_group, group in summary.groupby("macro_role_group"):
        axis.scatter(
            group["average_height"],
            group["average_weight"],
            s=group["player_count"] * 4,
            alpha=0.72,
            label=role_group,
            color=role_colors.get(role_group, "#666666"),
            edgecolors="white",
            linewidths=0.7,
        )
        for _, row in group.iterrows():
            axis.text(
                row["average_height"] + 0.1,
                row["average_weight"] + 0.1,
                row["final_archetype_id"],
                fontsize=6,
            )
    axis.set_title("Final Archetype Physical Profile")
    axis.set_xlabel("Average height")
    axis.set_ylabel("Average weight")
    axis.legend(title="Role group")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_archetype_profiles(
    final_players: pd.DataFrame, label_suggestions: pd.DataFrame
) -> None:
    for _, row in label_suggestions.iterrows():
        archetype_id = row["final_archetype_id"]
        group = final_players[final_players["final_archetype_id"] == archetype_id]
        profile = f"""# {archetype_id}: {row['suggested_label']}

## Summary

- Role group: {row['role_group']}
- Number of players: {int(row['number_of_players'])}
- Average height: {row['average_height']}
- Average weight: {row['average_weight']}
- Average age: {row['average_age']}
- Common foot: {row['common_foot']}

## Defining Features

- High features: {row['top_high_features']}
- Low features: {row['top_low_features']}

## Top Players by Minutes

{format_top_players(group)}

## Short Interpretation

This profile is automatically labelled from the strongest positive and negative action-feature z-scores. The label should be read as a scouting shorthand, not as a final truth.

## Caveats

- Labels are generated from event features only.
- Height, weight, age and foot are descriptive metadata, not clustering inputs.
- Player-team-competition rows mean the same player can appear in more than one competition context.
"""
        (PROFILE_DIR / f"ARCTYPE_{safe_filename(archetype_id)}.md").write_text(
            profile, encoding="utf-8"
        )


def format_top_players(group: pd.DataFrame, n: int = 10) -> str:
    rows = []
    top = group.sort_values("minutes", ascending=False).head(n)
    for rank, (_, player) in enumerate(top.iterrows(), start=1):
        rows.append(
            f"{rank}. {player.get('shortName')} - {player.get('team_name')} "
            f"({player.get('competition')}), {player.get('minutes'):.0f} minutes"
        )
    return "\n".join(rows)


def save_role_decision_trees(
    final_players: pd.DataFrame,
    final_feature_matrix: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    rules_sections = []
    for role_group in ["attacker", "midfielder", "defender"]:
        mask = final_players["macro_role_group"] == role_group
        role_players = final_players[mask].reset_index(drop=True)
        role_features = final_feature_matrix.loc[mask.to_numpy()].reset_index(drop=True)
        labels = role_players["final_archetype_id"].astype(str).to_numpy()
        if len(set(labels)) < 2:
            rules_sections.append(f"## {role_group}\n\nOnly one archetype; no tree fitted.\n")
            continue

        tree = DecisionTreeClassifier(max_depth=4, random_state=DEFAULT_RANDOM_STATE)
        tree.fit(role_features, labels)
        rules = export_text(tree, feature_names=feature_columns)
        rules_sections.append(f"## {role_group}\n\n```text\n{rules}\n```\n")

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
        axis.set_title(f"{role_group.title()} Final Archetype Decision Tree")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"{role_group}_archetype_tree.png", dpi=180)
        plt.close(fig)

    (TABLES_DIR / "final_archetype_decision_tree_rules.txt").write_text(
        "\n".join(rules_sections), encoding="utf-8"
    )


def safe_filename(value: object) -> str:
    return str(value).replace("/", "_").replace("\\", "_").replace(" ", "_")


def output_paths() -> list[Path]:
    return [
        MACRO_OUTPUT_PATH,
        FINAL_OUTPUT_PATH,
        TABLES_DIR / "final_macro_archetype_summary.csv",
        TABLES_DIR / "final_macro_archetype_top_players.csv",
        TABLES_DIR / "final_macro_archetype_feature_zscores.csv",
        TABLES_DIR / "final_subcluster_selection.csv",
        TABLES_DIR / "final_archetype_summary.csv",
        TABLES_DIR / "final_archetype_top_players.csv",
        TABLES_DIR / "final_archetype_feature_zscores.csv",
        TABLES_DIR / "archetype_label_suggestions.csv",
        DOCS_DIR / "ARCHETYPE_LABELS_TO_REVIEW.csv",
        FIGURE_DIR / "final_archetype_pca_scatter.png",
        FIGURE_DIR / "final_archetype_feature_heatmap.png",
        FIGURE_DIR / "final_archetype_role_composition.png",
        FIGURE_DIR / "final_archetype_physical_profile.png",
        FIGURE_DIR / "attacker_archetype_tree.png",
        FIGURE_DIR / "midfielder_archetype_tree.png",
        FIGURE_DIR / "defender_archetype_tree.png",
        TABLES_DIR / "final_archetype_decision_tree_rules.txt",
        PROFILE_DIR,
    ]


if __name__ == "__main__":
    main()
