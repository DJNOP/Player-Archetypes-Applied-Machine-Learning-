import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LATEST_FIGURES_DIR, LATEST_TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.team_composition import select_model_feature_columns  # noqa: E402


COMPOSITION_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_archetype_composition_wyscout.csv"
TARGETS = [
    "points_per_match",
    "goal_difference_per_match",
    "goals_for_per_match",
    "goals_against_per_match",
]


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not COMPOSITION_PATH.exists():
        raise FileNotFoundError(
            f"Missing team composition table: {COMPOSITION_PATH}. "
            "Run python scripts/03b_build_team_archetype_composition.py first."
        )

    composition = pd.read_csv(COMPOSITION_PATH)
    domestic = composition[composition["tournament_mode"] == False].copy()  # noqa: E712
    feature_columns = analysis_feature_columns(domestic)
    comparison = build_top_bottom_comparison(domestic, feature_columns)
    correlations = build_success_correlations(domestic, feature_columns)

    comparison.to_csv(LATEST_TABLES_DIR / "top_bottom_archetype_comparison.csv", index=False)
    correlations.to_csv(LATEST_TABLES_DIR / "archetype_success_correlations.csv", index=False)

    plot_top_bottom_heatmap(comparison, LATEST_FIGURES_DIR / "team_archetype_top_bottom_heatmap.png")
    plot_correlation_barplot(correlations, LATEST_FIGURES_DIR / "archetype_success_correlation_barplot.png")
    plot_team_pca_scatter(domestic, feature_columns, LATEST_FIGURES_DIR / "team_archetype_pca_scatter.png")

    top_diffs = (
        comparison.pivot(index="feature", columns="team_group", values="mean_value")
        .assign(top_minus_bottom=lambda df: df.get("top_quartile", 0) - df.get("bottom_quartile", 0))
        .sort_values("top_minus_bottom", key=lambda s: s.abs(), ascending=False)
        .head(8)
    )

    print("Team archetype pattern analysis complete.\n")
    print(f"Domestic rows: {len(domestic)}")
    print(f"Analysis features: {len(feature_columns)}")
    print("Largest top-vs-bottom differences:")
    print(top_diffs[["top_minus_bottom"]].to_string())
    print(f"Saved: {LATEST_TABLES_DIR / 'top_bottom_archetype_comparison.csv'}")
    print(f"Saved: {LATEST_TABLES_DIR / 'archetype_success_correlations.csv'}")


def analysis_feature_columns(df: pd.DataFrame) -> list[str]:
    model_features = select_model_feature_columns(df)
    keep = []
    for column in model_features:
        if column.startswith("minutes_share_") or column.endswith("_share") or column in {
            "archetype_diversity_shannon",
            "top_11_minutes_share",
            "top_15_minutes_share",
        }:
            keep.append(column)
    return keep


def build_top_bottom_comparison(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    work = df.copy()
    work["team_group"] = np.select(
        [
            work["rank_percentile"] >= 0.75,
            work["rank_percentile"] <= 0.25,
        ],
        ["top_quartile", "bottom_quartile"],
        default="middle",
    )
    rows = []
    for group_name, group in work.groupby("team_group"):
        for feature in feature_columns:
            rows.append(
                {
                    "team_group": group_name,
                    "feature": feature,
                    "mean_value": float(pd.to_numeric(group[feature], errors="coerce").mean()),
                    "team_count": len(group),
                }
            )
    wide = pd.DataFrame(rows)
    pivot = wide.pivot(index="feature", columns="team_group", values="mean_value")
    top = pivot.get("top_quartile", pd.Series(0.0, index=pivot.index))
    bottom = pivot.get("bottom_quartile", pd.Series(0.0, index=pivot.index))
    diff = (top - bottom).rename("top_minus_bottom")
    return (
        wide.merge(diff.reset_index(), on="feature", how="left")
        .sort_values(["top_minus_bottom", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )


def build_success_correlations(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    rows = []
    for feature in feature_columns:
        x = pd.to_numeric(df[feature], errors="coerce")
        for target in TARGETS:
            y = pd.to_numeric(df[target], errors="coerce")
            valid = x.notna() & y.notna()
            corr = float(x[valid].corr(y[valid])) if valid.sum() >= 3 and x[valid].nunique() > 1 else np.nan
            rows.append(
                {
                    "feature": feature,
                    "target": target,
                    "correlation": corr,
                    "abs_correlation": abs(corr) if not pd.isna(corr) else np.nan,
                    "rows": int(valid.sum()),
                }
            )
    return pd.DataFrame(rows).sort_values(["target", "abs_correlation"], ascending=[True, False])


def plot_top_bottom_heatmap(comparison: pd.DataFrame, path: Path) -> None:
    top_features = (
        comparison.drop_duplicates("feature")
        .assign(abs_diff=lambda df: df["top_minus_bottom"].abs())
        .sort_values("abs_diff", ascending=False)
        .head(25)["feature"]
    )
    pivot = (
        comparison[comparison["feature"].isin(top_features)]
        .pivot(index="feature", columns="team_group", values="mean_value")
        .reindex(top_features)
    )
    columns = [column for column in ["top_quartile", "middle", "bottom_quartile"] if column in pivot.columns]
    pivot = pivot[columns]
    fig, axis = plt.subplots(figsize=(8, max(7, 0.28 * len(pivot))))
    image = axis.imshow(pivot.values, cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(pivot.columns)))
    axis.set_xticklabels(pivot.columns, rotation=20, ha="right")
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels(pivot.index, fontsize=7)
    axis.set_title("Team Archetype Shares by Success Group")
    fig.colorbar(image, ax=axis, label="Mean share")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_correlation_barplot(correlations: pd.DataFrame, path: Path) -> None:
    subset = (
        correlations[correlations["target"] == "points_per_match"]
        .dropna(subset=["correlation"])
        .assign(abs_corr=lambda df: df["correlation"].abs())
        .sort_values("abs_corr", ascending=False)
        .head(20)
        .sort_values("correlation")
    )
    fig, axis = plt.subplots(figsize=(9, 8))
    colors = np.where(subset["correlation"] >= 0, "#1b9e77", "#d95f02")
    axis.barh(subset["feature"], subset["correlation"], color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Correlation with points per match")
    axis.set_title("Archetype Composition Correlations")
    axis.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_team_pca_scatter(df: pd.DataFrame, feature_columns: list[str], path: Path) -> None:
    x = df[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    coords = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(x))
    fig, axis = plt.subplots(figsize=(9, 7))
    scatter = axis.scatter(coords[:, 0], coords[:, 1], c=df["points_per_match"], cmap="viridis", s=60, alpha=0.85, edgecolors="white")
    for idx, row in df.reset_index(drop=True).iterrows():
        axis.text(coords[idx, 0] + 0.03, coords[idx, 1] + 0.03, str(row["team_name"])[:16], fontsize=5)
    axis.set_title("Team Archetype Composition PCA")
    axis.set_xlabel("PCA 1")
    axis.set_ylabel("PCA 2")
    fig.colorbar(scatter, ax=axis, label="Points per match")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
