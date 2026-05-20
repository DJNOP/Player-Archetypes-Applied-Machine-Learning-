import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, LATEST_FIGURES_DIR, LATEST_TABLES_DIR, PROCESSED_DATA_DIR  # noqa: E402
from src.goalkeeper_archetypes import cluster_goalkeepers  # noqa: E402


GOALKEEPER_PROCESSED_DIR = PROCESSED_DATA_DIR / "goalkeepers"
GOALKEEPER_FEATURES_PATH = GOALKEEPER_PROCESSED_DIR / "goalkeeper_features.csv"
GOALKEEPER_ARCHETYPES_PATH = GOALKEEPER_PROCESSED_DIR / "goalkeeper_archetypes.csv"
REPORT_PATH = DOCS_DIR / "GOALKEEPER_ARCHETYPE_METHOD.md"


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    GOALKEEPER_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    if not GOALKEEPER_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing goalkeeper feature table: {GOALKEEPER_FEATURES_PATH}. "
            "Run python scripts/05a_build_goalkeeper_features.py first."
        )
    gk = pd.read_csv(GOALKEEPER_FEATURES_PATH)
    archetypes, experiments, summary, top_players, zscores, features = cluster_goalkeepers(gk)

    archetypes.to_csv(GOALKEEPER_ARCHETYPES_PATH, index=False)
    experiments.to_csv(LATEST_TABLES_DIR / "goalkeeper_clustering_experiments.csv", index=False)
    summary.to_csv(LATEST_TABLES_DIR / "goalkeeper_archetype_summary.csv", index=False)
    top_players.to_csv(LATEST_TABLES_DIR / "goalkeeper_archetype_top_players.csv", index=False)
    zscores.to_csv(LATEST_TABLES_DIR / "goalkeeper_archetype_feature_zscores.csv", index=False)
    plot_pca(archetypes, LATEST_FIGURES_DIR / "goalkeeper_archetype_pca_scatter.png")
    plot_heatmap(zscores, LATEST_FIGURES_DIR / "goalkeeper_archetype_feature_heatmap.png")
    write_report(summary, experiments, features)

    print("Goalkeeper archetypes built.\n")
    print(f"Rows clustered: {len(archetypes)}")
    print(f"Feature count: {len(features)}")
    print("Labels:")
    for _, row in summary.iterrows():
        print(f"- {row['gk_archetype_id']}: {row['final_gk_label']} ({row['players']} rows)")
    print(f"Output: {GOALKEEPER_ARCHETYPES_PATH}")


def plot_pca(archetypes: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 6))
    for label, group in archetypes.groupby("final_gk_label"):
        axis.scatter(group["gk_pca_1"], group["gk_pca_2"], label=label, s=35, alpha=0.75)
    axis.set_xlabel("PCA 1")
    axis.set_ylabel("PCA 2")
    axis.set_title("Goalkeeper Archetype PCA")
    axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_heatmap(zscores: pd.DataFrame, path: Path) -> None:
    pivot = zscores.pivot(index="gk_archetype_id", columns="feature", values="z_score").fillna(0.0)
    fig, axis = plt.subplots(figsize=(10, 5))
    image = axis.imshow(pivot.values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    axis.set_xticks(range(len(pivot.columns)))
    axis.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=7)
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels(pivot.index)
    axis.set_title("Goalkeeper Archetype Feature Z-Scores")
    fig.colorbar(image, ax=axis, label="z-score")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(summary: pd.DataFrame, experiments: pd.DataFrame, features: list[str]) -> None:
    best = experiments.dropna(subset=["silhouette"]).sort_values("silhouette", ascending=False).head(1)
    best_text = "No valid silhouette row." if best.empty else (
        f"{best.iloc[0]['method']} k={int(best.iloc[0]['k'])}, silhouette {best.iloc[0]['silhouette']:.3f}"
    )
    labels = "\n".join(
        f"- `{row['gk_archetype_id']}`: {row['final_gk_label']} ({row['players']} rows)"
        for _, row in summary.iterrows()
    )
    report = f"""# Goalkeeper Archetype Method

## Why Goalkeepers Are Separate

Goalkeepers are clustered separately because their action profile is structurally different from outfield players. The frozen Wyscout outfield archetypes remain unchanged.

## Data Source

Goalkeeper features use the existing Wyscout public all-competition player feature table. The current processed FBref table does not contain a complete keeper-specific feature set for this phase.

## Available Features

Features used:

{format_bullets(features)}

Unavailable features are documented in `outputs/latest/tables/goalkeeper_feature_availability.csv`. Shot stopping, save percentage, goals against, clean sheets, and cross-claiming are not available in the current processed feature table and were not invented.

## Clustering

KMeans and Gaussian Mixture were tested for k=2..6. Best silhouette row:

{best_text}

## Labels

{labels}

Labels are auto-interpreted from feature z-scores and should be reviewed before being treated as final football labels.

## Limitations

- No shot-stopping data is available in the processed Wyscout feature table.
- Box-command features are only generic duel proxies.
- The labels are useful for squad construction, but weaker than the outfield archetype foundation.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def format_bullets(values: list[str]) -> str:
    return "\n".join(f"- `{value}`" for value in values)


if __name__ == "__main__":
    main()
