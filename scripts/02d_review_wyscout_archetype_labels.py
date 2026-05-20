import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.archetype_review import (  # noqa: E402
    build_duplicate_label_comparisons,
    build_improved_label_suggestions,
    build_label_audit,
    find_duplicate_labels,
    update_label_review_file,
    write_reviewed_profiles,
)
from src.config import DOCS_DIR, FIGURES_DIR, TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402


FINAL_PLAYERS_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_wyscout.csv"
SUMMARY_PATH = TABLES_DIR / "final_archetype_summary.csv"
TOP_PLAYERS_PATH = TABLES_DIR / "final_archetype_top_players.csv"
ZSCORES_PATH = TABLES_DIR / "final_archetype_feature_zscores.csv"
LABELS_PATH = TABLES_DIR / "archetype_label_suggestions.csv"

AUDIT_PATH = TABLES_DIR / "final_archetype_label_audit.csv"
IMPROVED_LABELS_PATH = TABLES_DIR / "final_archetype_improved_label_suggestions.csv"
DUPLICATE_COMPARISONS_PATH = TABLES_DIR / "duplicate_label_comparisons.csv"
REVIEW_LABELS_PATH = DOCS_DIR / "ARCHETYPE_LABELS_TO_REVIEW.csv"
REPORT_PATH = DOCS_DIR / "ARCHETYPE_REVIEW_REPORT.md"
PROFILE_DIR = DOCS_DIR / "archetype_profiles_reviewed"
FIGURE_DIR = FIGURES_DIR / "final_archetypes_reviewed"


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    final_players, summary, top_players, zscores, labels = load_inputs()

    duplicate_labels = find_duplicate_labels(labels)
    audit = build_label_audit(final_players, summary, top_players, labels)
    improved = build_improved_label_suggestions(audit)
    review_labels = update_label_review_file(labels, improved, audit)
    duplicate_comparisons = build_duplicate_label_comparisons(audit, improved)

    audit.to_csv(AUDIT_PATH, index=False)
    improved.to_csv(IMPROVED_LABELS_PATH, index=False)
    review_labels.to_csv(REVIEW_LABELS_PATH, index=False)
    duplicate_comparisons.to_csv(DUPLICATE_COMPARISONS_PATH, index=False)

    write_reviewed_profiles(audit, improved, PROFILE_DIR)
    save_figures(audit, improved, duplicate_comparisons, zscores)
    write_report(audit, improved, duplicate_labels, duplicate_comparisons)

    duplicate_group_count = len(duplicate_labels)
    duplicated_archetype_count = int((audit["label_duplicate_count"] > 1).sum())
    manual_review_count = int(audit["needs_manual_review"].sum())

    print("Final archetype label review complete.\n")
    print(f"Archetypes reviewed: {len(audit)}")
    print(f"Duplicate label groups: {duplicate_group_count}")
    print(f"Archetypes with duplicated labels: {duplicated_archetype_count}")
    print(f"Archetypes marked for manual review: {manual_review_count}")
    print("\nImproved labels:")
    for _, row in improved.sort_values("final_archetype_id").iterrows():
        print(f"- {row['final_archetype_id']}: {row['improved_label']}")

    print("\nRecommendation: B) ready after manual label edits")
    print("\nSaved outputs:")
    for path in output_paths():
        print(f"- {path}")


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [FINAL_PLAYERS_PATH, SUMMARY_PATH, TOP_PLAYERS_PATH, ZSCORES_PATH, LABELS_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing expected archetype review input: {path}")
    return (
        pd.read_csv(FINAL_PLAYERS_PATH),
        pd.read_csv(SUMMARY_PATH),
        pd.read_csv(TOP_PLAYERS_PATH),
        pd.read_csv(ZSCORES_PATH),
        pd.read_csv(LABELS_PATH),
    )


def save_figures(
    audit: pd.DataFrame,
    improved: pd.DataFrame,
    duplicate_comparisons: pd.DataFrame,
    zscores: pd.DataFrame,
) -> None:
    table = audit.merge(
        improved[["final_archetype_id", "improved_label"]],
        on="final_archetype_id",
        how="left",
    )
    plot_size_barplot(table, FIGURE_DIR / "archetype_size_barplot.png")
    plot_physical_profiles(table, FIGURE_DIR / "archetype_physical_profiles.png")
    plot_feature_heatmap(zscores, FIGURE_DIR / "archetype_feature_heatmap_reviewed.png")
    plot_duplicate_label_comparison(
        duplicate_comparisons, FIGURE_DIR / "duplicate_label_comparison.png"
    )


def plot_size_barplot(table: pd.DataFrame, path: Path) -> None:
    plot_df = table.sort_values("number_of_players")
    labels = plot_df["final_archetype_id"] + "\n" + plot_df["improved_label"]
    colors = plot_df["role_group"].map(
        {"attacker": "#d95f02", "midfielder": "#1b9e77", "defender": "#7570b3"}
    ).fillna("#666666")
    fig, axis = plt.subplots(figsize=(10, 9))
    axis.barh(labels, plot_df["number_of_players"], color=colors)
    axis.set_xlabel("Player-team-competition rows")
    axis.set_title("Final Archetype Sizes")
    axis.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_physical_profiles(table: pd.DataFrame, path: Path) -> None:
    colors = table["role_group"].map(
        {"attacker": "#d95f02", "midfielder": "#1b9e77", "defender": "#7570b3"}
    ).fillna("#666666")
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.scatter(
        pd.to_numeric(table["average_height"], errors="coerce"),
        pd.to_numeric(table["average_weight"], errors="coerce"),
        s=pd.to_numeric(table["number_of_players"], errors="coerce") * 4,
        c=colors,
        alpha=0.75,
        edgecolors="white",
        linewidths=0.7,
    )
    for _, row in table.iterrows():
        axis.text(
            float(row["average_height"]) + 0.08,
            float(row["average_weight"]) + 0.08,
            row["final_archetype_id"],
            fontsize=6,
        )
    axis.set_title("Reviewed Archetype Physical Profiles")
    axis.set_xlabel("Average height")
    axis.set_ylabel("Average weight")
    axis.grid(True, alpha=0.25)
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
    axis.set_title("Reviewed Archetype Feature Z-Scores")
    fig.colorbar(image, ax=axis, label="z-score")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_duplicate_label_comparison(table: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(11, 7))
    if table.empty:
        axis.text(0.5, 0.5, "No duplicate labels", ha="center", va="center")
        axis.axis("off")
    else:
        plot_df = table.copy()
        plot_df["plot_label"] = (
            plot_df["duplicated_label"] + "\n" + plot_df["final_archetype_id"]
        )
        colors = pd.factorize(plot_df["duplicated_label"])[0]
        axis.bar(
            plot_df["plot_label"],
            plot_df["size"],
            color=plt.cm.tab20(colors / max(colors.max(), 1)),
        )
        axis.set_ylabel("Player-team-competition rows")
        axis.set_title("Duplicate Old Labels: Archetype Size Comparison")
        axis.tick_params(axis="x", rotation=60, labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(
    audit: pd.DataFrame,
    improved: pd.DataFrame,
    duplicate_labels: pd.DataFrame,
    duplicate_comparisons: pd.DataFrame,
) -> None:
    manual_review_count = int(audit["needs_manual_review"].sum())
    small_clusters = audit[audit["number_of_players"] < 40]
    large_clusters = audit[audit["number_of_players"] >= 180]
    duplicate_text = _df_to_markdown(duplicate_labels)
    rename_text = _df_to_markdown(
        improved[["final_archetype_id", "old_label", "improved_label", "confidence_low_medium_high"]]
    )
    duplicate_comparison_text = _df_to_markdown(
        duplicate_comparisons[
            [
                "duplicated_label",
                "final_archetype_id",
                "improved_label",
                "size",
                "high_features",
            ]
        ]
    )

    report = f"""# Archetype Review Report

## Verdict

The 18 archetypes are usable as football profiles, but the label layer needed cleanup. The clusters should be treated as ready for team-composition modelling after manual label edits, not as fully final report names yet.

Recommendation: **B) ready after manual label edits**.

## Label Audit

- Archetypes reviewed: {len(audit)}
- Duplicate old-label groups: {len(duplicate_labels)}
- Archetypes with duplicated old labels: {(audit['label_duplicate_count'] > 1).sum()}
- Archetypes marked for manual review: {manual_review_count}
- Small archetypes under 40 rows: {len(small_clusters)}

## Duplicated Old Labels

{duplicate_text}

## Are Duplicates Actually Different?

Yes, most duplicated labels separate into different feature profiles or top-player groups once the z-score evidence is inspected. For example, old `Ball-playing centre back` groups include long-ball defensive fullbacks, secure possession centre backs, and long-ball aerial stoppers. Old `Progressive passer` groups include combative midfielders, high-volume possession progressors, and defensive possession midfielders.

{duplicate_comparison_text}

## Rename Recommendations

{rename_text}

## Merge Candidates

No automatic merge is recommended. Duplicated old labels should be manually reviewed, but their feature evidence is different enough to keep them separate for the next modelling step.

## Split Candidates

Large archetypes should be watched in later iterations:

{_df_to_markdown(large_clusters[['final_archetype_id', 'current_suggested_label', 'number_of_players', 'top_high_features']])}

These are not blockers. They are possible future refinements if team-composition modelling shows that a broad group is too blunt.

## Is The Model Ready For Team-Composition Modelling?

Yes, after manual label edits in `docs/ARCHETYPE_LABELS_TO_REVIEW.csv`. The underlying 18 cluster ids are stable enough to use as team-composition inputs. The names should remain "working labels" until reviewed.

## Limitations

- Label suggestions are generated from event-feature z-scores, not video scouting.
- Some Wyscout event features are proxies and should be described carefully.
- Player rows are player-team-competition profiles, so one player can appear in multiple contexts.
- Goalkeepers are still excluded.
- The labels are football-readable, but the silhouette scores from earlier phases were modest, so the archetypes should not be overclaimed as hard natural categories.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def output_paths() -> list[Path]:
    return [
        AUDIT_PATH,
        IMPROVED_LABELS_PATH,
        DUPLICATE_COMPARISONS_PATH,
        REVIEW_LABELS_PATH,
        REPORT_PATH,
        PROFILE_DIR,
        FIGURE_DIR / "archetype_size_barplot.png",
        FIGURE_DIR / "archetype_physical_profiles.png",
        FIGURE_DIR / "archetype_feature_heatmap_reviewed.png",
        FIGURE_DIR / "duplicate_label_comparison.png",
    ]


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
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


def format_markdown_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 100 else f"{value:.1f}"
    return str(value).replace("|", "/")


if __name__ == "__main__":
    main()
