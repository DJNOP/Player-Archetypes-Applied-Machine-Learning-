import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, LATEST_FIGURES_DIR, LATEST_REPORTS_DIR, LATEST_TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.team_composition import select_model_feature_columns  # noqa: E402
from src.team_success_models import choose_best_model, evaluate_models, validate_logo_split  # noqa: E402


COMPOSITION_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_archetype_composition_wyscout.csv"
REPORT_PATH = DOCS_DIR / "TEAM_COMPOSITION_MODELLING_REPORT.md"
TARGETS = ["points_per_match", "goal_difference_per_match", "rank_percentile"]


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    if not COMPOSITION_PATH.exists():
        raise FileNotFoundError(
            f"Missing team composition table: {COMPOSITION_PATH}. "
            "Run python scripts/03b_build_team_archetype_composition.py first."
        )

    composition = pd.read_csv(COMPOSITION_PATH)
    domestic = composition[composition["tournament_mode"] == False].copy()  # noqa: E712
    feature_columns = select_model_feature_columns(domestic)
    validate_logo_split(domestic)

    results, coefficients, permutation, predictions = evaluate_models(
        domestic,
        feature_columns=feature_columns,
        targets=TARGETS,
        group_column="competition",
    )
    results.to_csv(LATEST_TABLES_DIR / "team_success_model_results.csv", index=False)
    coefficients.to_csv(LATEST_TABLES_DIR / "team_success_model_coefficients.csv", index=False)
    permutation.to_csv(LATEST_TABLES_DIR / "team_success_permutation_importance.csv", index=False)

    plot_predicted_vs_actual(predictions, results, LATEST_FIGURES_DIR / "team_success_predicted_vs_actual.png")
    plot_feature_importance(coefficients, permutation, LATEST_FIGURES_DIR / "team_success_feature_importance.png")
    plot_cv_results(results, LATEST_FIGURES_DIR / "team_success_cv_results.png")
    write_report(domestic, feature_columns, results, coefficients, permutation)
    (LATEST_REPORTS_DIR / REPORT_PATH.name).write_text(
        REPORT_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )

    best = choose_best_model(results, target="points_per_match")
    baseline = results[
        (results["target"] == "points_per_match")
        & (results["validation"] == best["validation"])
        & (results["model"] == "baseline_mean")
    ].iloc[0]

    print("Team success modelling complete.\n")
    print(f"Domestic rows: {len(domestic)}")
    print(f"Competitions: {', '.join(sorted(domestic['competition'].unique()))}")
    print(f"Features: {len(feature_columns)}")
    print(
        "Best points_per_match model: "
        f"{best['model']} ({best['validation']}), MAE={best['mae']:.3f}, "
        f"RMSE={best['rmse']:.3f}, R2={best['r2']:.3f}"
    )
    print(
        "Baseline comparison: "
        f"MAE={baseline['mae']:.3f}, RMSE={baseline['rmse']:.3f}, R2={baseline['r2']:.3f}"
    )
    print(f"Saved: {LATEST_TABLES_DIR / 'team_success_model_results.csv'}")
    print(f"Report: {REPORT_PATH}")


def plot_predicted_vs_actual(predictions: pd.DataFrame, results: pd.DataFrame, path: Path) -> None:
    best = choose_best_model(results, target="points_per_match")
    subset = predictions[
        (predictions["target"] == "points_per_match")
        & (predictions["validation"] == best["validation"])
        & (predictions["model"] == best["model"])
    ].copy()
    fig, axis = plt.subplots(figsize=(7, 7))
    axis.scatter(subset["actual"], subset["predicted"], s=58, alpha=0.82, edgecolors="white")
    low = min(subset["actual"].min(), subset["predicted"].min())
    high = max(subset["actual"].max(), subset["predicted"].max())
    axis.plot([low, high], [low, high], color="black", linewidth=1)
    axis.set_xlabel("Actual points per match")
    axis.set_ylabel("Predicted points per match")
    axis.set_title(f"Predicted vs Actual: {best['model']}")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_feature_importance(coefficients: pd.DataFrame, permutation: pd.DataFrame, path: Path) -> None:
    ridge = coefficients[
        (coefficients["target"] == "points_per_match")
        & (coefficients["model"] == "ridge")
    ].copy()
    if not ridge.empty:
        plot_df = (
            ridge.assign(abs_value=lambda df: df["coefficient"].abs())
            .sort_values("abs_value", ascending=False)
            .head(20)
            .sort_values("coefficient")
        )
        value_col = "coefficient"
        title = "Ridge Coefficients for Points per Match"
    else:
        plot_df = (
            permutation[permutation["target"] == "points_per_match"]
            .sort_values("importance_mean", ascending=False)
            .head(20)
            .sort_values("importance_mean")
        )
        value_col = "importance_mean"
        title = "Permutation Importance for Points per Match"

    fig, axis = plt.subplots(figsize=(9, 8))
    colors = np.where(plot_df[value_col] >= 0, "#1b9e77", "#d95f02")
    axis.barh(plot_df["feature"], plot_df[value_col], color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_title(title)
    axis.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_cv_results(results: pd.DataFrame, path: Path) -> None:
    subset = results[results["target"] == "points_per_match"].copy()
    subset["label"] = subset["validation"] + "\n" + subset["model"]
    subset = subset.sort_values(["validation", "mae"])
    fig, axis = plt.subplots(figsize=(11, 6))
    axis.bar(range(len(subset)), subset["mae"], color="#4c78a8")
    axis.set_xticks(range(len(subset)))
    axis.set_xticklabels(subset["label"], rotation=45, ha="right", fontsize=7)
    axis.set_ylabel("MAE")
    axis.set_title("Team Success CV Results: Points per Match")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(
    domestic: pd.DataFrame,
    feature_columns: list[str],
    results: pd.DataFrame,
    coefficients: pd.DataFrame,
    permutation: pd.DataFrame,
) -> None:
    competitions = ", ".join(sorted(domestic["competition"].unique()))
    best = choose_best_model(results, target="points_per_match")
    baseline = results[
        (results["target"] == "points_per_match")
        & (results["validation"] == best["validation"])
        & (results["model"] == "baseline_mean")
    ].iloc[0]
    improves = float(best["mae"]) < float(baseline["mae"])
    top_bottom = load_optional_table("top_bottom_archetype_comparison.csv")
    correlations = load_optional_table("archetype_success_correlations.csv")
    top_diffs = format_top_differences(top_bottom)
    top_corrs = format_top_correlations(correlations)
    top_features = format_top_model_features(coefficients, permutation)

    report = f"""# Team Composition Modelling Report

## Scope

This is an association and explanation analysis, not causal proof and not a betting or gambling model. No betting odds are used.

The archetype labels come from unsupervised Wyscout event clustering and human interpretation. Team sample size is limited, so results should be treated cautiously.

## Data

- Domestic team-competition rows: {len(domestic)}
- Competitions used for domestic modelling: {competitions}
- Composition features used by models: {len(feature_columns)}
- Main target: `points_per_match`
- Secondary targets: `goal_difference_per_match`, `rank_percentile`

Tournament rows are built and retained in the composition table, but excluded from the default domestic model.

## Top vs Bottom Archetype Patterns

Largest top-vs-bottom differences:

{top_diffs}

Strongest correlations with success metrics:

{top_corrs}

## Model Results

Best points-per-match model by MAE:

- Model: {best['model']}
- Validation: {best['validation']}
- MAE: {best['mae']:.3f}
- RMSE: {best['rmse']:.3f}
- R2: {best['r2']:.3f}

Baseline on the same validation:

- MAE: {baseline['mae']:.3f}
- RMSE: {baseline['rmse']:.3f}
- R2: {baseline['r2']:.3f}

Improves on baseline by MAE: {'yes' if improves else 'no'}.

## Associated Features

Most prominent model features:

{top_features}

## Stability And Uncertainty

Leave-One-Competition-Out validation is the main check because it tests whether associations transfer across domestic leagues. KFold is secondary. With only {len(domestic)} domestic team-competition rows, R2 and feature importance can move around, so the results should be interpreted as weak-to-moderate evidence unless improvements over baseline are consistent.

## Limitations

- Association, not causal proof.
- No betting odds are used.
- Archetype labels are human interpretations of unsupervised clusters.
- Domestic team sample is small.
- Wyscout public data covers one season/tournament slice rather than many seasons.
- Team quality is influenced by player quality, coaching, injuries, tactics, and schedule strength, not only archetype composition.

## Readiness For Phase 4

Review these Phase 3 results first. If the associations are meaningful enough for the project report, proceed to Phase 4 dream-team/current-player matching. If the results are weak or unstable, revise team-level features before dream-team work.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def load_optional_table(filename: str) -> pd.DataFrame | None:
    path = LATEST_TABLES_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return None


def format_top_differences(df: pd.DataFrame | None, n: int = 8) -> str:
    if df is None or df.empty:
        return "_Run `scripts/03c_analyze_team_archetype_patterns.py` to populate this section._"
    pivot = df.pivot(index="feature", columns="team_group", values="mean_value")
    pivot["top_minus_bottom"] = pivot.get("top_quartile", 0) - pivot.get("bottom_quartile", 0)
    rows = (
        pivot.assign(abs_diff=lambda frame: frame["top_minus_bottom"].abs())
        .sort_values("abs_diff", ascending=False)
        .head(n)
    )
    return "\n".join(f"- `{idx}`: top-minus-bottom {row['top_minus_bottom']:.3f}" for idx, row in rows.iterrows())


def format_top_correlations(df: pd.DataFrame | None, n: int = 8) -> str:
    if df is None or df.empty:
        return "_Run `scripts/03c_analyze_team_archetype_patterns.py` to populate this section._"
    rows = (
        df[df["target"] == "points_per_match"]
        .dropna(subset=["correlation"])
        .sort_values("abs_correlation", ascending=False)
        .head(n)
    )
    return "\n".join(f"- `{row['feature']}`: r={row['correlation']:.3f}" for _, row in rows.iterrows())


def format_top_model_features(coefficients: pd.DataFrame, permutation: pd.DataFrame, n: int = 10) -> str:
    ridge = coefficients[
        (coefficients["target"] == "points_per_match")
        & (coefficients["model"] == "ridge")
    ].copy()
    if not ridge.empty:
        rows = ridge.assign(abs_coef=lambda df: df["coefficient"].abs()).sort_values("abs_coef", ascending=False).head(n)
        return "\n".join(f"- `{row['feature']}`: coefficient {row['coefficient']:.3f}" for _, row in rows.iterrows())
    rows = (
        permutation[permutation["target"] == "points_per_match"]
        .sort_values("importance_mean", ascending=False)
        .head(n)
    )
    return "\n".join(f"- `{row['feature']}`: importance {row['importance_mean']:.3f}" for _, row in rows.iterrows())


if __name__ == "__main__":
    main()
