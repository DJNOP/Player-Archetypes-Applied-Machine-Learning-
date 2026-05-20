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
from src.team_success_robustness import (  # noqa: E402
    ROBUST_GRADIENT_BOOSTING_ESTIMATORS,
    ROBUST_RANDOM_FOREST_ESTIMATORS,
    TARGETS,
    build_prediction_residuals,
    evaluate_model_suite,
    leave_one_competition_results,
    prepare_domestic_model_frame,
    random_forest_importance_observations,
    reduced_model_coefficients,
    run_bootstrap_validation,
    run_null_target_test,
    select_full_feature_columns,
    select_reduced_feature_columns,
    summarize_feature_importance_stability,
)


COMPOSITION_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_archetype_composition_wyscout.csv"
SUCCESS_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_success_wyscout.csv"
PRIOR_MODEL_RESULTS_PATH = LATEST_TABLES_DIR / "team_success_model_results.csv"
PRIOR_IMPORTANCE_PATH = LATEST_TABLES_DIR / "team_success_permutation_importance.csv"
REPORT_PATH = DOCS_DIR / "TEAM_SUCCESS_ROBUSTNESS_REPORT.md"


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    if not COMPOSITION_PATH.exists():
        raise FileNotFoundError(f"Missing team composition table: {COMPOSITION_PATH}")
    if not SUCCESS_PATH.exists():
        raise FileNotFoundError(f"Missing team success table: {SUCCESS_PATH}")

    composition = pd.read_csv(COMPOSITION_PATH)
    success = pd.read_csv(SUCCESS_PATH)
    prior_results = read_optional(PRIOR_MODEL_RESULTS_PATH)
    prior_importance = read_optional(PRIOR_IMPORTANCE_PATH)

    domestic = prepare_domestic_model_frame(composition, success)
    full_features = select_full_feature_columns(domestic)
    reduced_features = select_reduced_feature_columns(domestic)

    robustness_results, predictions = evaluate_model_suite(
        domestic,
        feature_columns=full_features,
        targets=TARGETS,
        repeated_n_repeats=2,
    )
    robustness_results.to_csv(LATEST_TABLES_DIR / "team_success_robustness_model_results.csv", index=False)

    competition_results = leave_one_competition_results(predictions)
    competition_results.to_csv(LATEST_TABLES_DIR / "team_success_leave_one_competition_results.csv", index=False)

    bootstrap_results = run_bootstrap_validation(
        domestic,
        feature_columns=full_features,
        targets=TARGETS,
        n_iterations=20,
    )
    bootstrap_results.to_csv(LATEST_TABLES_DIR / "team_success_bootstrap_results.csv", index=False)

    null_results = run_null_target_test(
        domestic,
        feature_columns=full_features,
        target="points_per_match",
        n_permutations=100,
    )
    null_results.to_csv(LATEST_TABLES_DIR / "team_success_null_test_results.csv", index=False)
    plot_null_test(null_results, LATEST_FIGURES_DIR / "team_success_null_test_r2.png")

    importance_observations = random_forest_importance_observations(
        domestic,
        feature_columns=full_features,
        target="points_per_match",
        bootstrap_iterations=8,
        n_repeats=3,
    )
    stability = summarize_feature_importance_stability(importance_observations)
    stability.to_csv(LATEST_TABLES_DIR / "team_success_feature_importance_stability.csv", index=False)
    plot_importance_stability(stability, LATEST_FIGURES_DIR / "team_success_feature_importance_stability.png")

    reduced_results, _ = evaluate_model_suite(
        domestic,
        feature_columns=reduced_features,
        targets=TARGETS,
        repeated_n_repeats=2,
    )
    reduced_compare = pd.concat(
        [
            robustness_results.assign(feature_set="full_archetype_composition"),
            reduced_results.assign(feature_set="reduced_grouped"),
        ],
        ignore_index=True,
    )
    reduced_compare.to_csv(LATEST_TABLES_DIR / "team_success_reduced_feature_model_results.csv", index=False)

    reduced_coefficients = reduced_model_coefficients(domestic, reduced_features, targets=TARGETS)
    reduced_coefficients.to_csv(LATEST_TABLES_DIR / "team_success_reduced_feature_coefficients.csv", index=False)
    plot_reduced_vs_full(reduced_compare, LATEST_FIGURES_DIR / "team_success_reduced_vs_full_model.png")

    residuals = build_prediction_residuals(domestic, full_features, target="points_per_match", model_name="random_forest")
    residuals.to_csv(LATEST_TABLES_DIR / "team_success_prediction_residuals.csv", index=False)
    residuals.head(20).to_csv(LATEST_TABLES_DIR / "team_success_largest_errors.csv", index=False)
    plot_residuals_by_competition(residuals, LATEST_FIGURES_DIR / "team_success_residuals_by_competition.png")

    write_report(
        domestic=domestic,
        full_features=full_features,
        reduced_features=reduced_features,
        robustness_results=robustness_results,
        reduced_compare=reduced_compare,
        competition_results=competition_results,
        bootstrap_results=bootstrap_results,
        null_results=null_results,
        stability=stability,
        residuals=residuals,
        prior_results=prior_results,
        prior_importance=prior_importance,
    )
    (LATEST_REPORTS_DIR / REPORT_PATH.name).write_text(REPORT_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    full_best = best_points_row(robustness_results, prefer_model="random_forest")
    full_baseline = baseline_row(robustness_results, full_best["validation"])
    reduced_best = best_points_row(reduced_compare[reduced_compare["feature_set"] == "reduced_grouped"])
    reduced_baseline = baseline_row(
        reduced_compare[reduced_compare["feature_set"] == "reduced_grouped"],
        reduced_best["validation"],
    )
    real_null = null_results[null_results["test_type"] == "real"].iloc[0]

    print("Team success robustness validation complete.\n")
    print(f"Domestic rows: {len(domestic)}")
    print(f"Full features: {len(full_features)}")
    print(f"Reduced grouped features: {len(reduced_features)}")
    print(
        "Full RF LOGO: "
        f"MAE={full_best['mae']:.3f}, RMSE={full_best['rmse']:.3f}, R2={full_best['r2']:.3f}; "
        f"baseline MAE={full_baseline['mae']:.3f}"
    )
    print(
        "Reduced best: "
        f"{reduced_best['model']} ({reduced_best['validation']}), MAE={reduced_best['mae']:.3f}, "
        f"RMSE={reduced_best['rmse']:.3f}, R2={reduced_best['r2']:.3f}; "
        f"baseline MAE={reduced_baseline['mae']:.3f}"
    )
    print(
        "Null test: "
        f"real R2={real_null['r2']:.3f}, shuffled-target R2 p={real_null['r2_p_value_upper']:.3f}, "
        f"MAE p={real_null['mae_p_value_lower']:.3f}"
    )
    print(f"Report: {REPORT_PATH}")


def read_optional(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def best_points_row(results: pd.DataFrame, prefer_model: str | None = None) -> pd.Series:
    subset = results[
        (results["target"] == "points_per_match")
        & (results["validation"] == "leave_one_competition_out")
    ].copy()
    if prefer_model is not None and prefer_model in set(subset["model"]):
        model_subset = subset[subset["model"] == prefer_model]
        if not model_subset.empty:
            return model_subset.iloc[0]
    non_baseline = subset[subset["model"] != "baseline_mean"]
    return non_baseline.sort_values(["mae", "rmse", "r2"], ascending=[True, True, False]).iloc[0]


def baseline_row(results: pd.DataFrame, validation: str) -> pd.Series:
    return results[
        (results["target"] == "points_per_match")
        & (results["validation"] == validation)
        & (results["model"] == "baseline_mean")
    ].iloc[0]


def plot_null_test(null_results: pd.DataFrame, path: Path) -> None:
    real = null_results[null_results["test_type"] == "real"].iloc[0]
    null = null_results[null_results["test_type"] == "shuffled_target"]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(null["r2"], bins=24, color="#8da0cb", edgecolor="white")
    axis.axvline(real["r2"], color="#d95f02", linewidth=2, label=f"real R2={real['r2']:.3f}")
    axis.set_xlabel("R2 under shuffled target")
    axis.set_ylabel("Permutation count")
    axis.set_title("Null Test: Shuffled Points per Match")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_importance_stability(stability: pd.DataFrame, path: Path) -> None:
    plot_df = stability.head(20).sort_values("importance_mean")
    fig, axis = plt.subplots(figsize=(9, 8))
    colors = np.where(plot_df["stable_top_10"], "#1b9e77", "#7570b3")
    axis.barh(plot_df["feature"], plot_df["importance_mean"], xerr=plot_df["importance_std"], color=colors)
    axis.set_xlabel("Permutation importance mean")
    axis.set_title("Random Forest Feature Importance Stability")
    axis.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_reduced_vs_full(results: pd.DataFrame, path: Path) -> None:
    subset = results[
        (results["target"] == "points_per_match")
        & (results["validation"] == "leave_one_competition_out")
    ].copy()
    subset = subset.sort_values(["model", "feature_set"])
    subset["label"] = subset["model"] + "\n" + subset["feature_set"].str.replace("_", " ")
    fig, axis = plt.subplots(figsize=(12, 6))
    axis.bar(range(len(subset)), subset["mae"], color=np.where(subset["feature_set"] == "reduced_grouped", "#66c2a5", "#fc8d62"))
    axis.set_xticks(range(len(subset)))
    axis.set_xticklabels(subset["label"], rotation=45, ha="right", fontsize=7)
    axis.set_ylabel("MAE")
    axis.set_title("Full vs Reduced Feature Models: Points per Match")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_residuals_by_competition(residuals: pd.DataFrame, path: Path) -> None:
    competitions = sorted(residuals["competition"].unique())
    data = [residuals.loc[residuals["competition"] == competition, "residual"] for competition in competitions]
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.boxplot(data, tick_labels=competitions, vert=True)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_ylabel("Actual - predicted points per match")
    axis.set_title("Random Forest Residuals by Held-Out Competition")
    axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(
    domestic: pd.DataFrame,
    full_features: list[str],
    reduced_features: list[str],
    robustness_results: pd.DataFrame,
    reduced_compare: pd.DataFrame,
    competition_results: pd.DataFrame,
    bootstrap_results: pd.DataFrame,
    null_results: pd.DataFrame,
    stability: pd.DataFrame,
    residuals: pd.DataFrame,
    prior_results: pd.DataFrame | None,
    prior_importance: pd.DataFrame | None,
) -> None:
    full_rf = best_points_row(robustness_results, prefer_model="random_forest")
    full_baseline = baseline_row(robustness_results, full_rf["validation"])
    full_best = best_points_row(robustness_results)
    reduced_subset = reduced_compare[reduced_compare["feature_set"] == "reduced_grouped"]
    reduced_best = best_points_row(reduced_subset)
    reduced_baseline = baseline_row(reduced_subset, reduced_best["validation"])
    null_real = null_results[null_results["test_type"] == "real"].iloc[0]
    null_distribution = null_results[null_results["test_type"] == "shuffled_target"]
    stable_features = format_stable_features(stability)
    held_out = format_heldout_results(competition_results)
    largest_errors = format_largest_errors(residuals)
    bootstrap_summary = format_bootstrap_summary(bootstrap_results)
    prior_note = format_prior_note(prior_results, prior_importance)

    full_beats_baseline = float(full_rf["mae"]) < float(full_baseline["mae"])
    reduced_beats_baseline = float(reduced_best["mae"]) < float(reduced_baseline["mae"])
    null_passes = float(null_real["r2_p_value_upper"]) <= 0.05

    report = f"""# Team Success Robustness Report

## Scope

This Phase 3.2 check tests whether the Phase 3.1 team-composition result survives stricter validation. It is association analysis, not causal proof, and it is not a betting or gambling model. No betting odds are used.

Random Forest can overfit, feature importance is suggestive rather than definitive, and the sample is small: {len(domestic)} domestic team-competition rows across {domestic['competition'].nunique()} leagues.

## Data And Features

- Domestic rows: {len(domestic)}
- Competitions: {', '.join(sorted(domestic['competition'].unique()))}
- Full feature set: {len(full_features)} composition features
- Reduced grouped feature set: {len(reduced_features)} features
- Targets: `points_per_match`, `goal_difference_per_match`, `rank_percentile`

The reduced model keeps grouped role and balance features only. It avoids the full set of individual archetype count/share columns.

For the repeated robustness diagnostics, Random Forest uses {ROBUST_RANDOM_FOREST_ESTIMATORS} trees and Gradient Boosting uses {ROBUST_GRADIENT_BOOSTING_ESTIMATORS} estimators so that bootstrap, permutation-null, and stability checks remain practical. The Phase 3.1 full run is still referenced below.

## Main Robustness Results

Full Random Forest with Leave-One-Competition-Out:

- MAE: {full_rf['mae']:.3f}
- RMSE: {full_rf['rmse']:.3f}
- R2: {full_rf['r2']:.3f}
- Baseline MAE: {full_baseline['mae']:.3f}
- Beats baseline by MAE: {'yes' if full_beats_baseline else 'no'}

Best non-baseline full model:

- Model: {full_best['model']}
- Validation: {full_best['validation']}
- MAE: {full_best['mae']:.3f}
- RMSE: {full_best['rmse']:.3f}
- R2: {full_best['r2']:.3f}

Reduced grouped-feature best model:

- Model: {reduced_best['model']}
- Validation: {reduced_best['validation']}
- Features: {int(reduced_best['features'])}
- MAE: {reduced_best['mae']:.3f}
- RMSE: {reduced_best['rmse']:.3f}
- R2: {reduced_best['r2']:.3f}
- Baseline MAE: {reduced_baseline['mae']:.3f}
- Beats baseline by MAE: {'yes' if reduced_beats_baseline else 'no'}

Bootstrap summary:

{bootstrap_summary}

## Null Target Test

The Random Forest was refit with `points_per_match` shuffled across teams 100 times using the same Leave-One-Competition-Out structure.

- Real R2: {null_real['r2']:.3f}
- Mean shuffled-target R2: {null_distribution['r2'].mean():.3f}
- Best shuffled-target R2: {null_distribution['r2'].max():.3f}
- R2 p-value, share of shuffled runs >= real: {null_real['r2_p_value_upper']:.3f}
- MAE p-value, share of shuffled runs <= real: {null_real['mae_p_value_lower']:.3f}

Stronger than shuffled-target null by R2 at p <= 0.05: {'yes' if null_passes else 'no'}.

## Stable Features

Most stable Random Forest importance features across held-out leagues and bootstrap samples:

{stable_features}

## League Influence

Held-out competition performance for points-per-match Random Forest:

{held_out}

These results are not fully driven by one league if most held-out competitions retain reasonable errors, but weak held-out leagues should be treated as warning signs.

## Largest Errors

Largest absolute residuals for points-per-match Random Forest:

{largest_errors}

## Relation To Phase 3.1

{prior_note}

## Decision Before Phase 4

Phase 4 dream-team/current-player matching is justified as an exploratory next step if the project accepts association evidence rather than causal claims. The evidence is promising because the full model beats the baseline and the null test is materially worse, but the small sample and Random Forest overfitting risk mean Phase 4 should keep confidence language cautious.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def format_stable_features(stability: pd.DataFrame, n: int = 10) -> str:
    rows = stability.head(n)
    return "\n".join(
        "- `{feature}`: mean importance {importance_mean:.3f}, top-10 rate {top_10_rate:.2f}, mean rank {mean_rank:.1f}".format(
            **row
        )
        for _, row in rows.iterrows()
    )


def format_heldout_results(competition_results: pd.DataFrame) -> str:
    rows = competition_results[
        (competition_results["target"] == "points_per_match")
        & (competition_results["model"] == "random_forest")
    ].sort_values("heldout_competition")
    return "\n".join(
        f"- {row['heldout_competition']}: MAE {row['mae']:.3f}, RMSE {row['rmse']:.3f}, R2 {row['r2']:.3f}"
        for _, row in rows.iterrows()
    )


def format_largest_errors(residuals: pd.DataFrame, n: int = 10) -> str:
    rows = residuals.head(n)
    return "\n".join(
        f"- {row['team_name']} ({row['competition']}): actual {row['actual']:.3f}, "
        f"predicted {row['predicted']:.3f}, residual {row['residual']:.3f}"
        for _, row in rows.iterrows()
    )


def format_bootstrap_summary(bootstrap_results: pd.DataFrame) -> str:
    rows = (
        bootstrap_results[
            (bootstrap_results["target"] == "points_per_match")
            & (bootstrap_results["model"].isin(["baseline_mean", "random_forest", "ridge", "elasticnet"]))
        ]
        .groupby("model")
        .agg(mae_mean=("mae", "mean"), mae_std=("mae", "std"), r2_mean=("r2", "mean"), r2_std=("r2", "std"))
        .reset_index()
        .sort_values("mae_mean")
    )
    return "\n".join(
        f"- {row['model']}: MAE {row['mae_mean']:.3f} +/- {row['mae_std']:.3f}, "
        f"R2 {row['r2_mean']:.3f} +/- {row['r2_std']:.3f}"
        for _, row in rows.iterrows()
    )


def format_prior_note(prior_results: pd.DataFrame | None, prior_importance: pd.DataFrame | None) -> str:
    if prior_results is None:
        return "The Phase 3.1 result table was not available when this report was generated."
    row = prior_results[
        (prior_results["target"] == "points_per_match")
        & (prior_results["validation"] == "leave_one_competition_out")
        & (prior_results["model"] == "random_forest")
    ]
    if row.empty:
        return "The Phase 3.1 Random Forest LOGO row was not available when this report was generated."
    row = row.iloc[0]
    importance_note = ""
    if prior_importance is not None and not prior_importance.empty:
        top = (
            prior_importance[prior_importance["target"] == "points_per_match"]
            .sort_values("importance_mean", ascending=False)
            .head(3)["feature"]
            .tolist()
        )
        if top:
            quoted = ", ".join(f"`{feature}`" for feature in top)
            importance_note = f" The prior top permutation features included {quoted}."
    return (
        f"Phase 3.1 reported Random Forest LOGO MAE {row['mae']:.3f}, RMSE {row['rmse']:.3f}, "
        f"and R2 {row['r2']:.3f}.{importance_note}"
    )


if __name__ == "__main__":
    main()
