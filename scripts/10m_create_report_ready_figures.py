import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.report_style import (  # noqa: E402
    REPORT_READY_MANIFEST_DIR,
    ROLE_COLORS,
    add_figure_note,
    clean_feature_label,
    prepare_report_ready_dirs,
    role_color,
    save_report_figure,
    set_report_style,
    short_archetype_label,
    wrap_label,
)


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / path)


def find_existing(paths: list[str]) -> Path | None:
    for path in paths:
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            return candidate
    return None


def register(rows: list[dict[str, object]], stem: str, source: str, description: str) -> None:
    rows.append(
        {
            "asset_stem": stem,
            "png": f"outputs/report_ready/figures/{stem}.png",
            "pdf": f"outputs/report_ready/figures/{stem}.pdf",
            "source_table": source,
            "description": description,
        }
    )


def fig01_pipeline(rows: list[dict[str, object]]) -> None:
    steps = [
        ("Wyscout\nopen events", "data"),
        ("Player\nfeatures", "features"),
        ("18 outfield\narchetypes", "archetypes"),
        ("Team\ncomposition", "team"),
        ("Success\nmodel", "model"),
        ("Squad template\n+ formation fit", "squad"),
    ]
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.axis("off")
    xs = np.linspace(0.08, 0.92, len(steps))
    for idx, ((label, _kind), x) in enumerate(zip(steps, xs)):
        ax.text(
            x,
            0.55,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f5f5f5", edgecolor="#4c78a8", linewidth=1.4),
        )
        if idx < len(steps) - 1:
            ax.annotate("", xy=(xs[idx + 1] - 0.06, 0.55), xytext=(x + 0.06, 0.55), arrowprops=dict(arrowstyle="->", lw=1.4, color="#555"))
    ax.set_title("Project pipeline", loc="left", fontweight="bold")
    add_figure_note(fig, "Stable report path only; appendix experiments are not required for the main result.")
    save_report_figure(fig, "fig01_pipeline_overview")
    register(rows, "fig01_pipeline_overview", "project structure", "Pipeline overview diagram.")


def fig02_heatmap(rows: list[dict[str, object]]) -> None:
    players = read_csv("data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv")
    features = [
        "passes_per90",
        "key_passes_per90",
        "crosses_per90",
        "long_passes_per90",
        "shots_per90",
        "goals_per90",
        "dribbles_per90",
        "offensive_duels_per90",
        "defensive_duels_per90",
        "tackles_per90",
        "interceptions_per90",
        "clearances_per90",
        "pass_accuracy",
        "duel_win_rate",
        "defensive_activity_p90",
        "ball_winning_p90",
        "creative_activity_p90",
        "shooting_intensity",
        "crossing_intensity",
    ]
    features = [feature for feature in features if feature in players.columns]
    order = (
        players.groupby(["role_group", "final_manual_label"], as_index=False)
        .size()
        .sort_values(["role_group", "final_manual_label"])
    )
    means = players.groupby("final_manual_label")[features].mean().loc[order["final_manual_label"]]
    zscores = (means - means.mean()) / means.std(ddof=0).replace(0, np.nan)
    zscores = zscores.fillna(0).clip(-2.5, 2.5)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    image = ax.imshow(zscores.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-2.2, vmax=2.2)
    ax.set_yticks(range(len(zscores.index)))
    ax.set_yticklabels([short_archetype_label(label, 24) for label in zscores.index], fontsize=7)
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels([wrap_label(clean_feature_label(feature), 12) for feature in features], rotation=45, ha="right", fontsize=7)
    ax.set_title("Archetype feature profiles", loc="left", fontweight="bold")
    cbar = fig.colorbar(image, ax=ax, shrink=0.8)
    cbar.set_label("Cluster mean z-score")
    add_figure_note(fig, "Values are standardized across archetypes; red indicates above-average profile strength.")
    save_report_figure(fig, "fig02_archetype_feature_heatmap")
    register(rows, "fig02_archetype_feature_heatmap", "data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv", "Clean final archetype feature heatmap.")


def fig03_pca(rows: list[dict[str, object]]) -> None:
    players = read_csv("data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv")
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    for role, group in players.groupby("role_group"):
        ax.scatter(group["pca_1"], group["pca_2"], s=12, alpha=0.35, label=str(role).title(), color=role_color(role))
    centroids = players.groupby(["final_manual_label", "role_group"], as_index=False)[["pca_1", "pca_2"]].mean()
    for idx, row in centroids.iterrows():
        ax.text(row["pca_1"], row["pca_2"], str(idx + 1), fontsize=7, ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=role_color(row["role_group"]), lw=0.8))
    legend_text = "\n".join(f"{idx + 1}. {label}" for idx, label in enumerate(centroids["final_manual_label"]))
    ax.text(1.03, 0.98, legend_text, transform=ax.transAxes, va="top", fontsize=6)
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("Archetype embedding overview", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False)
    add_figure_note(fig, "PCA is only a 2D summary of the full feature space.")
    save_report_figure(fig, "fig03_archetype_embedding_overview")
    register(rows, "fig03_archetype_embedding_overview", "data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv", "Clean PCA overview of frozen archetypes.")


def fig04_top_bottom(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/top_bottom_archetype_comparison.csv")
    diff = data[["feature", "top_minus_bottom"]].drop_duplicates().copy()
    diff["abs_diff"] = diff["top_minus_bottom"].abs()
    diff = diff.sort_values("abs_diff", ascending=False).head(10).sort_values("top_minus_bottom")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = ["#386cb0" if value < 0 else "#d95f02" for value in diff["top_minus_bottom"]]
    ax.barh([wrap_label(clean_feature_label(f), 28) for f in diff["feature"]], diff["top_minus_bottom"], color=colors)
    ax.axvline(0, color="#333", lw=1)
    ax.set_xlabel("Top quartile minus bottom quartile average share")
    ax.set_title("Largest top-vs-bottom archetype differences", loc="left", fontweight="bold")
    add_figure_note(fig, "Positive values are more common in top teams; this is descriptive, not causal.")
    save_report_figure(fig, "fig04_top_bottom_archetype_differences")
    register(rows, "fig04_top_bottom_archetype_differences", "outputs/final_report/tables/top_bottom_archetype_comparison.csv", "Clean top-bottom archetype difference chart.")


def fig05_model_performance(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/team_success_robustness_model_results.csv")
    data = data[(data["target"].eq("points_per_match")) & (data["validation"].eq("leave_one_competition_out"))].copy()
    order = ["baseline_mean", "ridge", "elasticnet", "random_forest", "gradient_boosting"]
    data["model"] = pd.Categorical(data["model"], categories=order, ordered=True)
    data = data.sort_values("model")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(data["model"].astype(str), data["mae"], color="#4c78a8")
    axes[0].set_ylabel("MAE")
    axes[0].set_title("Prediction error", loc="left")
    axes[0].tick_params(axis="x", rotation=35)
    axes[1].bar(data["model"].astype(str), data["r2"], color="#59a14f")
    axes[1].axhline(0, color="#333", lw=1)
    axes[1].set_ylabel("R2")
    axes[1].set_title("Explained variance", loc="left")
    axes[1].tick_params(axis="x", rotation=35)
    fig.suptitle("Team-success model performance vs baseline", x=0.01, ha="left", fontweight="bold")
    add_figure_note(fig, "Leave-One-Competition-Out validation; lower MAE and higher R2 are better.")
    save_report_figure(fig, "fig05_model_performance_vs_baseline")
    register(rows, "fig05_model_performance_vs_baseline", "outputs/final_report/tables/team_success_robustness_model_results.csv", "Clean model performance chart.")


def fig06_predicted_actual(rows: list[dict[str, object]]) -> None:
    path = find_existing([
        "outputs/archive/20260515_212451/tables/team_success_prediction_residuals.csv",
        "outputs/latest/tables/team_success_prediction_residuals.csv",
    ])
    if path is None:
        return
    data = pd.read_csv(path)
    data = data[(data["target"].eq("points_per_match")) & (data["validation"].eq("leave_one_competition_out")) & (data["model"].eq("random_forest"))].copy()
    fig, ax = plt.subplots(figsize=(6.2, 5.5))
    ax.scatter(data["actual"], data["predicted"], alpha=0.7, color="#4c78a8")
    low = min(data["actual"].min(), data["predicted"].min())
    high = max(data["actual"].max(), data["predicted"].max())
    ax.plot([low, high], [low, high], color="#333", linestyle="--", lw=1)
    for _, row in data.sort_values("abs_error", ascending=False).head(5).iterrows():
        ax.text(row["actual"], row["predicted"], str(row["team_name"]), fontsize=7)
    ax.set_xlabel("Actual points per match")
    ax.set_ylabel("Predicted points per match")
    ax.set_title("Predicted vs actual team success", loc="left", fontweight="bold")
    add_figure_note(fig, "Largest residual teams are labelled; predictions are cross-validated diagnostics.")
    save_report_figure(fig, "fig06_predicted_vs_actual_team_success")
    register(rows, "fig06_predicted_vs_actual_team_success", str(path.relative_to(PROJECT_ROOT)), "Clean predicted-vs-actual diagnostic.")


def fig07_importance(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/team_success_feature_importance_stability.csv")
    data = data.sort_values(["stable_top_10", "top_10_rate", "importance_mean"], ascending=False).head(12).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh([wrap_label(clean_feature_label(f), 30) for f in data["feature"]], data["importance_mean"], color="#4c78a8")
    ax.set_xlabel("Mean permutation importance")
    ax.set_title("Stable team-composition features", loc="left", fontweight="bold")
    add_figure_note(fig, "Features shown are frequent top-10 signals across robustness resamples.")
    save_report_figure(fig, "fig07_stable_feature_importance")
    register(rows, "fig07_stable_feature_importance", "outputs/final_report/tables/team_success_feature_importance_stability.csv", "Clean feature importance chart.")


def fig08_template(rows: list[dict[str, object]]) -> None:
    model = read_csv("outputs/final_report/tables/squad_template_model_informed.csv")
    balanced_path = find_existing(["outputs/latest/tables/squad_template_balanced_with_gk.csv", "outputs/archive/20260515_212451/tables/squad_template_balanced.csv"])
    balanced = pd.read_csv(balanced_path) if balanced_path else model.copy()
    role = pd.concat(
        [
            model.groupby("role_group", as_index=False)["target_minutes_share"].sum().assign(template="Model-informed"),
            balanced.groupby("role_group", as_index=False)["target_minutes_share"].sum().assign(template="Balanced"),
        ],
        ignore_index=True,
    )
    pivot = role.pivot(index="role_group", columns="template", values="target_minutes_share").fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    pivot.loc[[r for r in ["defender", "midfielder", "attacker", "goalkeeper"] if r in pivot.index]].plot.bar(ax=ax, color=["#4c78a8", "#f28e2b"])
    ax.set_ylabel("Target minutes share")
    ax.set_xlabel("")
    ax.set_title("Squad template role balance", loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=0)
    add_figure_note(fig, "Templates translate model associations into plausible role-balanced squad mixes.")
    save_report_figure(fig, "fig08_squad_template_comparison")
    register(rows, "fig08_squad_template_comparison", "outputs/final_report/tables/squad_template_model_informed.csv", "Clean squad template role-balance chart.")


def fig09_formation(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/formation_fit_scores_available_data.csv")
    if "squad" in data.columns:
        data = data[data["squad"].astype(str).str.contains("starting_xi", case=False, na=False)].copy()
    data = data.sort_values("fit_score", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(data["formation"], data["fit_score"], color="#4c78a8")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Role-slot fit score")
    ax.set_title("Formation fit scores", loc="left", fontweight="bold")
    add_figure_note(fig, "Role-balance diagnostic only; not a real tactical or coach model.")
    save_report_figure(fig, "fig09_formation_fit_scores")
    register(rows, "fig09_formation_fit_scores", "outputs/final_report/tables/formation_fit_scores_available_data.csv", "Clean formation fit chart.")


def fig10_goalkeepers(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/goalkeeper_archetype_summary.csv").sort_values("players")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh([wrap_label(label, 28) for label in data["final_gk_label"]], data["players"], color=ROLE_COLORS["goalkeeper"])
    for idx, row in enumerate(data.itertuples()):
        ax.text(row.players + 2, idx, f"avg min {row.avg_minutes:.0f}", va="center", fontsize=8)
    ax.set_xlabel("Goalkeepers")
    ax.set_title("Goalkeeper archetypes", loc="left", fontweight="bold")
    add_figure_note(fig, "GK labels are distribution-focused because shot-stopping data is unavailable.")
    save_report_figure(fig, "fig10_goalkeeper_archetypes")
    register(rows, "fig10_goalkeeper_archetypes", "outputs/final_report/tables/goalkeeper_archetype_summary.csv", "Clean goalkeeper archetype summary.")


def appendix_figures(rows: list[dict[str, object]]) -> None:
    granularity = read_csv("outputs/deep_dive/tables/archetype_granularity_results.csv")
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(granularity["target_archetypes"], granularity["stability_ari"], marker="o", color="#4c78a8", label="Stability ARI")
    ax1.set_xlabel("Target archetypes")
    ax1.set_ylabel("Stability ARI")
    ax2 = ax1.twinx()
    ax2.bar(granularity["target_archetypes"], granularity["invalid_tiny_clusters_below_15"], alpha=0.25, color="#e15759", label="Invalid tiny clusters")
    ax2.set_ylabel("Tiny clusters below 15 players")
    ax1.set_title("Archetype granularity tradeoff", loc="left", fontweight="bold")
    add_figure_note(fig, "18 remains most reportable; 30 is future-app material; 45/60 fragment.")
    save_report_figure(fig, "appendix_figA1_archetype_granularity_tradeoff")
    register(rows, "appendix_figA1_archetype_granularity_tradeoff", "outputs/deep_dive/tables/archetype_granularity_results.csv", "Appendix granularity tradeoff.")

    xt = read_csv("data/processed/action_value/xt_grid_values.csv")
    xt = xt[xt["grid_name"].eq("12x8")].copy()
    grid = xt.pivot(index="y_bin", columns="x_bin", values="xt_value").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    image = ax.imshow(grid.to_numpy(), cmap="viridis", aspect="auto")
    ax.set_xlabel("Pitch x-zone")
    ax.set_ylabel("Pitch y-zone")
    ax.set_title("Expected Threat grid (12x8)", loc="left", fontweight="bold")
    fig.colorbar(image, ax=ax, label="xT value")
    add_figure_note(fig, "Experimental action-value appendix; public Wyscout approximation.")
    save_report_figure(fig, "appendix_figA2_action_value_xt_heatmap")
    register(rows, "appendix_figA2_action_value_xt_heatmap", "data/processed/action_value/xt_grid_values.csv", "Appendix xT heatmap.")

    av = read_csv("outputs/action_value_validation/tables/action_value_team_success_robustness.csv")
    av = av[(av["target"].eq("points_per_match")) & (av["validation"].eq("leave_one_competition_out")) & (av["model"].ne("baseline_mean"))].copy()
    best = av.sort_values("mae").groupby("setup", as_index=False).first().sort_values("r2")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh([wrap_label(s, 24) for s in best["setup"]], best["r2"], color="#8c6bb1")
    ax.axvline(0, color="#333", lw=1)
    ax.set_xlabel("Best LOGO R2")
    ax.set_title("Action-value model comparison", loc="left", fontweight="bold")
    add_figure_note(fig, "Soft action-value profiles improve association but stay appendix-only.")
    save_report_figure(fig, "appendix_figA3_action_value_model_comparison")
    register(rows, "appendix_figA3_action_value_model_comparison", "outputs/action_value_validation/tables/action_value_team_success_robustness.csv", "Appendix action-value model comparison.")

    cf_path = PROJECT_ROOT / "outputs/counterfactual_team_building_v2/tables/recommendation_confidence_v2.csv"
    if cf_path.exists():
        cf = pd.read_csv(cf_path)
        counts = cf["recommendation_confidence_v2"].value_counts().reindex(["high", "medium", "low"]).fillna(0)
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.bar(counts.index, counts.values, color=["#59a14f", "#f2cf5b", "#e15759"])
        ax.set_ylabel("Recommendations")
        ax.set_title("Counterfactual recommendation confidence", loc="left", fontweight="bold")
        add_figure_note(fig, "Counterfactual lab is future work; high confidence requires analogue support and low extrapolation risk.")
        save_report_figure(fig, "appendix_figA4_counterfactual_confidence")
        register(rows, "appendix_figA4_counterfactual_confidence", "outputs/counterfactual_team_building_v2/tables/recommendation_confidence_v2.csv", "Appendix counterfactual confidence chart.")


def main() -> None:
    prepare_report_ready_dirs(archive_existing=False)
    set_report_style()
    rows: list[dict[str, object]] = []
    fig01_pipeline(rows)
    fig02_heatmap(rows)
    fig03_pca(rows)
    fig04_top_bottom(rows)
    fig05_model_performance(rows)
    fig06_predicted_actual(rows)
    fig07_importance(rows)
    fig08_template(rows)
    fig09_formation(rows)
    fig10_goalkeepers(rows)
    appendix_figures(rows)
    pd.DataFrame(rows).to_csv(REPORT_READY_MANIFEST_DIR / "report_ready_figure_sources.csv", index=False)
    print(f"Report-ready figures created: {len(rows)} stems ({len(rows) * 2} files including PDF).")


if __name__ == "__main__":
    main()
