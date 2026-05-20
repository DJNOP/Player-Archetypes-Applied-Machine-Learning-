from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.final_plot_cleanup import add_note, set_clean_style, wrap_label  # noqa: E402
from src.labeling_helpers import add_team_snapshot_labels, decode_escaped_unicode  # noqa: E402
from src.latest_outputs import (  # noqa: E402
    LATEST_FIGURES_DIR,
    LATEST_PRESENTATION_DIR,
    LATEST_TABLES_DIR,
    append_latest_manifest,
    ensure_latest_dirs,
    figure_manifest_rows,
    manifest_row,
    save_latest_figure,
)


PERFORMANCE_SOURCE = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "team_success_robustness_model_results.csv"
RESIDUAL_SOURCE = PROJECT_ROOT / "outputs" / "archive" / "20260515_212451" / "tables" / "team_success_prediction_residuals.csv"
TOP_BOTTOM_SOURCE = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "top_bottom_archetype_comparison.csv"
TEAM_COMPOSITION_SOURCE = PROJECT_ROOT / "data" / "processed" / "wyscout" / "team_archetype_composition_wyscout.csv"
RESIDUAL_META = LATEST_TABLES_DIR / "team_success_prediction_team_season_metadata.csv"


MODEL_NAMES = {
    "baseline_mean": "Baseline",
    "ridge": "Ridge",
    "elasticnet": "ElasticNet",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


def clean_feature(value: object) -> str:
    text = str(value).replace("minutes_share_", "").replace("share_", "").replace("_", " ")
    replacements = {
        "possession progressor share": "Possession progressors",
        "creative attacker share": "Creative attackers",
        "wide creator share": "Wide creators",
        "ball winning midfielder share": "Ball-winning mids",
        "defender minutes share": "Defender minutes",
        "midfielder minutes share": "Midfielder minutes",
        "attacker minutes share": "Attacker minutes",
        "archetype diversity shannon": "Archetype diversity",
    }
    return replacements.get(text, text.title())


def model_performance_plot() -> list[Path]:
    data = pd.read_csv(PERFORMANCE_SOURCE)
    data = data[data["target"].eq("points_per_match") & data["validation"].eq("leave_one_competition_out")].copy()
    order = ["baseline_mean", "ridge", "elasticnet", "random_forest", "gradient_boosting"]
    data["model_order"] = data["model"].map({name: idx for idx, name in enumerate(order)})
    data = data.sort_values("model_order")
    data["model_label"] = data["model"].map(MODEL_NAMES).fillna(data["model"])

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4))
    colors = ["#999999" if model == "baseline_mean" else "#4c78a8" for model in data["model"]]
    axes[0].barh(data["model_label"], data["mae"], color=colors)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("MAE (lower is better)")
    axes[0].set_title("Prediction error", loc="left", fontweight="bold")
    for y, value in enumerate(data["mae"]):
        axes[0].text(value + 0.006, y, f"{value:.3f}", va="center", fontsize=8)

    colors_r2 = ["#999999" if model == "baseline_mean" else "#59a14f" for model in data["model"]]
    axes[1].barh(data["model_label"], data["r2"], color=colors_r2)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="#333333", linewidth=0.8)
    axes[1].set_xlabel("R² (higher is better)")
    axes[1].set_title("Explained variation", loc="left", fontweight="bold")
    for y, value in enumerate(data["r2"]):
        axes[1].text(value + 0.015, y, f"{value:.3f}", va="center", fontsize=8)

    fig.suptitle("Team-success model beats the baseline", x=0.02, y=1.02, ha="left", fontweight="bold")
    add_note(fig, "Leave-One-Competition-Out validation on domestic team-season rows; association, not causal proof.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig05_team_success_model_performance_clean_v2")


def residual_plot() -> list[Path]:
    residuals = pd.read_csv(RESIDUAL_SOURCE)
    residuals = residuals[
        residuals["target"].eq("points_per_match")
        & residuals["validation"].eq("leave_one_competition_out")
        & residuals["model"].eq("random_forest")
    ].copy()
    residuals["team_name"] = residuals["team_name"].map(decode_escaped_unicode)
    residuals = add_team_snapshot_labels(residuals)
    residuals["label"] = residuals["team_snapshot_label"]
    residuals.to_csv(RESIDUAL_META, index=False)

    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    for competition, group in residuals.groupby("competition_label"):
        ax.scatter(group["actual"], group["predicted"], s=30, alpha=0.72, label=competition, edgecolor="white", linewidth=0.3)
    lo = min(residuals["actual"].min(), residuals["predicted"].min()) - 0.05
    hi = max(residuals["actual"].max(), residuals["predicted"].max()) + 0.05
    ax.plot([lo, hi], [lo, hi], color="#333333", linestyle="--", linewidth=1)
    labels = residuals.sort_values("abs_error", ascending=False).head(7)
    for _, row in labels.iterrows():
        ax.annotate(
            row["label"],
            (row["actual"], row["predicted"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=7,
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5),
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual points per match")
    ax.set_ylabel("Predicted points per match")
    ax.set_title("Predicted vs actual team-season success", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    add_note(fig, "Random Forest, Leave-One-Competition-Out. Labels show the largest residual team-season snapshots.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig06_predicted_vs_actual_team_success_team_season")


def top_bottom_plot() -> list[Path]:
    data = pd.read_csv(TOP_BOTTOM_SOURCE)
    deltas = data[["feature", "top_minus_bottom"]].drop_duplicates().copy()
    deltas["abs_delta"] = deltas["top_minus_bottom"].abs()
    plot = deltas.sort_values("abs_delta", ascending=False).head(12).sort_values("top_minus_bottom")
    plot["feature_label"] = plot["feature"].map(clean_feature)
    colors = ["#d95f02" if value > 0 else "#386cb0" for value in plot["top_minus_bottom"]]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.barh(plot["feature_label"], plot["top_minus_bottom"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Top-quartile minus bottom-quartile share")
    ax.set_title("Archetype composition differences between stronger and weaker teams", loc="left", fontweight="bold")
    add_note(fig, "Descriptive comparison only; differences are associations, not proof that changing one role causes success.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig04_top_bottom_archetype_differences_v2")


def presentation_story(performance: list[Path], residuals: pd.DataFrame | None = None) -> list[Path]:
    perf = pd.read_csv(PERFORMANCE_SOURCE)
    perf = perf[perf["target"].eq("points_per_match") & perf["validation"].eq("leave_one_competition_out")].copy()
    perf["model_label"] = perf["model"].map(MODEL_NAMES).fillna(perf["model"])
    perf = perf[perf["model"].isin(["baseline_mean", "random_forest", "gradient_boosting"])].copy()
    top_bottom = pd.read_csv(TOP_BOTTOM_SOURCE)[["feature", "top_minus_bottom"]].drop_duplicates()
    top_bottom = top_bottom.assign(abs_delta=lambda df: df["top_minus_bottom"].abs()).sort_values("abs_delta", ascending=False).head(6)
    res = pd.read_csv(RESIDUAL_META)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    axes[0].bar(perf["model_label"], perf["r2"], color=["#999999", "#4c78a8", "#59a14f"][: len(perf)])
    axes[0].set_ylabel("R²")
    axes[0].set_title("Beats baseline", loc="left", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].scatter(res["actual"], res["predicted"], color="#4c78a8", alpha=0.7, s=22)
    lo = min(res["actual"].min(), res["predicted"].min()) - 0.05
    hi = max(res["actual"].max(), res["predicted"].max()) + 0.05
    axes[1].plot([lo, hi], [lo, hi], "--", color="#333333", linewidth=1)
    axes[1].set_xlabel("Actual PPM")
    axes[1].set_ylabel("Predicted PPM")
    axes[1].set_title("Team-season predictions", loc="left", fontweight="bold")

    top_bottom = top_bottom.sort_values("top_minus_bottom")
    axes[2].barh(top_bottom["feature"].map(clean_feature), top_bottom["top_minus_bottom"], color="#d95f02")
    axes[2].set_title("What differs", loc="left", fontweight="bold")
    axes[2].set_xlabel("Top - bottom")
    add_note(fig, "Team-composition signals are predictive associations, not transfer guarantees.")
    return save_latest_figure(fig, LATEST_PRESENTATION_DIR, "slide_team_success_story")


def main() -> None:
    ensure_latest_dirs()
    set_clean_style()
    rows = []
    performance_paths = model_performance_plot()
    residual_paths = residual_plot()
    top_bottom_paths = top_bottom_plot()
    story_paths = presentation_story(performance_paths)
    rows += figure_manifest_rows(performance_paths, PERFORMANCE_SOURCE, "main_report", "Use in report", "Clean v2 team-success model performance plot.", "")
    rows += figure_manifest_rows(residual_paths, RESIDUAL_SOURCE, "main_report", "Use in report", "Team-season predicted-vs-actual plot with largest residuals labelled.", "")
    rows += figure_manifest_rows(top_bottom_paths, TOP_BOTTOM_SOURCE, "main_report", "Use in report", "Top-vs-bottom archetype differences with clearer labels.", "Descriptive only.")
    rows += figure_manifest_rows(story_paths, PERFORMANCE_SOURCE, "presentation", "Use in slides", "One-slide team-success story.", "Association, not causality.")
    rows.append(manifest_row(RESIDUAL_SOURCE, RESIDUAL_META, "csv", "plot_metadata", "Team-season labels used in prediction plot.", "Team names decoded from escaped Unicode."))
    append_latest_manifest(rows)
    print("Team-success intuitive plots created.")


if __name__ == "__main__":
    main()

