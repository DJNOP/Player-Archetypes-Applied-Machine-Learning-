from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.labeling_helpers import add_player_snapshot_labels, add_team_snapshot_labels, decode_escaped_unicode, normalize_name  # noqa: E402
from src.plot_style import (  # noqa: E402
    FINAL_PLOTS_DIR,
    PALETTE,
    REPORT_SIZE,
    ROLE_COLORS,
    SLIDE_SIZE,
    add_footnote,
    add_title,
    manifest_entry,
    prepare_final_plot_dirs,
    repel_annotations,
    role_color,
    save_final_figure,
    set_project_plot_style,
    short_feature_label,
    wrap_text,
    write_manifest,
)


SCRIPT_NAME = "scripts/16a_build_final_plot_package.py"

PLAYER_SOURCE = PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv"
TEAM_SOURCE = PROJECT_ROOT / "data" / "processed" / "wyscout" / "team_archetype_composition_wyscout.csv"
TEAM_RESULTS = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "team_success_robustness_model_results.csv"
RESIDUALS = PROJECT_ROOT / "outputs" / "archive" / "20260515_212451" / "tables" / "team_success_prediction_residuals.csv"
TOP_BOTTOM = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "top_bottom_archetype_comparison.csv"
FEATURE_IMPORTANCE = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "team_success_feature_importance_stability.csv"
SQUAD_TEMPLATE = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "squad_template_model_informed.csv"
FORMATION_FIT = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "formation_fit_scores_available_data.csv"
GK_SUMMARY = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "goalkeeper_archetype_summary.csv"
ZSCORES = PROJECT_ROOT / "outputs" / "archive" / "20260515_212451" / "tables" / "final_wyscout_archetype_feature_zscores.csv"
DATA_COVERAGE = PROJECT_ROOT / "outputs" / "latest" / "tables" / "data_coverage_overview.csv"
FEATURE_FAMILY = PROJECT_ROOT / "outputs" / "latest" / "tables" / "stable_feature_family_overview.csv"
STATSBOMB_MATCHES = PROJECT_ROOT / "data" / "processed" / "statsbomb_overlap" / "enhanced_statsbomb_to_wyscout_matches.csv"
STATSBOMB_CONF = PROJECT_ROOT / "outputs" / "statsbomb_overlap_improvement" / "tables" / "statsbomb_assignment_confidence_comparison.csv"
ACTION_RESULTS = PROJECT_ROOT / "outputs" / "action_value_validation" / "tables" / "action_value_team_success_robustness.csv"
XT_GRID = PROJECT_ROOT / "data" / "processed" / "action_value" / "xt_grid_values.csv"

LABEL_REPORT = FINAL_PLOTS_DIR / "label_placement_report.csv"
HEATMAP_META = FINAL_PLOTS_DIR / "archetype_matrix_role_metadata.csv"

REQUIRED_INPUTS = [
    PLAYER_SOURCE,
    TEAM_SOURCE,
    TEAM_RESULTS,
    RESIDUALS,
    TOP_BOTTOM,
    FEATURE_IMPORTANCE,
    SQUAD_TEMPLATE,
    FORMATION_FIT,
    GK_SUMMARY,
    ZSCORES,
    DATA_COVERAGE,
    FEATURE_FAMILY,
    ACTION_RESULTS,
    XT_GRID,
]

MODEL_NAMES = {
    "baseline_mean": "Baseline",
    "ridge": "Ridge",
    "elasticnet": "ElasticNet",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}

FAMOUS = [
    ("Messi", ["messi"]),
    ("Cristiano Ronaldo", ["cristiano", "ronaldo"]),
    ("De Bruyne", ["de", "bruyne"]),
    ("Kane", ["kane"]),
    ("Rodri", ["rodri"]),
    ("Salah", ["salah"]),
    ("Dani Alves", ["dani", "alves"]),
    ("Vertonghen", ["vertonghen"]),
    ("Robben", ["robben"]),
    ("Chiesa", ["chiesa"]),
    ("Sterling", ["sterling"]),
    ("Lewandowski", ["lewandowski"]),
    ("Mbappé", ["mbappe"]),
    ("Modrić", ["modric"]),
]


def load_players() -> pd.DataFrame:
    players = add_player_snapshot_labels(pd.read_csv(PLAYER_SOURCE))
    for column in ["fullName", "shortName", "team_name", "final_manual_label"]:
        players[f"{column}_clean"] = players[column].map(decode_escaped_unicode)
    players["name_search"] = players["fullName_clean"].map(normalize_name) + " " + players["shortName_clean"].map(normalize_name)
    return players


def validate_inputs_before_rebuild() -> None:
    missing = [path for path in REQUIRED_INPUTS if not path.exists()]
    if missing:
        message = "\n".join(f"- {path}" for path in missing)
        raise SystemExit(
            "Final plot rebuild skipped because required local/archived source inputs are missing.\n"
            "The prebuilt package in outputs/final_plots remains the GitHub-ready artifact.\n"
            f"Missing inputs:\n{message}"
        )


def find_famous(players: pd.DataFrame, limit: int = 14) -> pd.DataFrame:
    rows = []
    for label, parts in FAMOUS:
        mask = pd.Series(True, index=players.index)
        for part in parts:
            mask &= players["name_search"].str.contains(rf"(?<![a-z0-9]){part}(?![a-z0-9])", regex=True, na=False)
        matches = players[mask].copy()
        if matches.empty:
            continue
        row = matches.sort_values("minutes", ascending=False).iloc[0].to_dict()
        row["plot_label"] = label
        rows.append(row)
    return pd.DataFrame(rows).sort_values("minutes", ascending=False).head(limit)


def scatter_background(ax: plt.Axes, players: pd.DataFrame, alpha: float = 0.16, size: int = 18) -> None:
    for role, group in players.groupby("role_group"):
        ax.scatter(group["pca_1"], group["pca_2"], s=size, alpha=alpha, color=role_color(role), label=str(role).title(), linewidths=0)


def add_centres(ax: plt.Axes, players: pd.DataFrame) -> pd.DataFrame:
    centres = players.groupby(["final_manual_label_clean", "role_group"], as_index=False)[["pca_1", "pca_2"]].mean()
    for _, row in centres.iterrows():
        ax.scatter(row["pca_1"], row["pca_2"], s=90, marker="X", color="white", edgecolor=role_color(row["role_group"]), linewidth=1.6, zorder=5)
    return centres


def data_usage_layers(stem: str) -> dict[str, object]:
    layers = [
        ("Raw events", "one row per action\npasses, shots, duels"),
        ("Player snapshots", "events aggregated per\nplayer-team-season"),
        ("Archetypes", "18 frozen outfield\nprofiles"),
        ("Team snapshots", "archetype minutes per\nteam-season"),
        ("Success model", "points per match\nwith validation"),
    ]
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.axis("off")
    colors = ["#eef5fb", "#edf7f2", "#fff5e6", "#f4f0f7", "#f9eeee"]
    edges = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["purple"], PALETTE["vermillion"]]
    for i, ((title, subtitle), fc, ec) in enumerate(zip(layers, colors, edges)):
        ax.text(i, 0.62, title, ha="center", va="center", fontsize=18, fontweight="bold", bbox=dict(boxstyle="round,pad=0.46", fc=fc, ec=ec, lw=1.8))
        ax.text(i, 0.30, subtitle, ha="center", va="center", fontsize=11, color="#555555")
        if i < len(layers) - 1:
            ax.annotate("", xy=(i + 0.72, 0.62), xytext=(i + 0.28, 0.62), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))
    ax.set_xlim(-0.55, len(layers) - 0.45)
    ax.set_ylim(0, 1)
    ax.set_title("How the data becomes model input", loc="left", fontweight="bold", fontsize=22)
    add_footnote(fig, "Raw data is event-based; the main modelling tables are aggregated player/team snapshots.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "How the data becomes model input", "presentation/report", "Layered view from raw events to team-success model.")


def pipeline(stem: str) -> dict[str, object]:
    steps = ["Wyscout\nevents", "Player\nfeatures", "Frozen\narchetypes", "Team\ncomposition", "Validated\nteam model", "Squad + role\ninterpretation"]
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.axis("off")
    for i, step in enumerate(steps):
        ax.text(i, 0.55, step, ha="center", va="center", fontsize=16, fontweight="bold", bbox=dict(boxstyle="round,pad=0.42", fc="#f7f7f7", ec=PALETTE["blue"], lw=1.5))
        if i < len(steps) - 1:
            ax.annotate("", xy=(i + 0.70, 0.55), xytext=(i + 0.30, 0.55), arrowprops=dict(arrowstyle="->", color="#333333", lw=1.6))
    ax.set_xlim(-0.6, len(steps) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_title("Stable project pipeline", loc="left", fontweight="bold", fontsize=22)
    add_footnote(fig, "Appendix branches validate or extend the stable Wyscout pipeline; they do not replace it.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Stable project pipeline", "presentation/report", "Clean workflow overview.")


def dataset_overview(stem: str) -> dict[str, object]:
    data = pd.read_csv(DATA_COVERAGE).dropna(subset=["count"]).copy()
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.barh(data["item"], data["count"].astype(float), color=PALETTE["blue"])
    ax.set_xscale("log")
    ax.set_xlabel("Count (log scale)")
    add_title(ax, "Dataset scale", "Wyscout event data becomes player and team snapshot tables")
    for y, value in enumerate(data["count"].astype(float)):
        ax.text(value * 1.08, y, f"{int(value):,}", va="center", fontsize=10)
    add_footnote(fig, "Counts use the current local processed/open Wyscout files.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Dataset scale", "presentation/report", "Counts of competitions, events, snapshots, and archetypes.")


def competition_coverage(stem: str, players: pd.DataFrame) -> dict[str, object]:
    coverage = players.groupby(["competition_label", "season_label"], as_index=False).size()
    coverage["label"] = coverage["competition_label"] + " " + coverage["season_label"].astype(str)
    coverage = coverage.sort_values("size")
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.barh(coverage["label"], coverage["size"], color=PALETTE["green"])
    ax.set_xlabel("Outfield player snapshots")
    add_title(ax, "Competition coverage", "Each row is a player-team-competition/season snapshot")
    for y, value in enumerate(coverage["size"]):
        ax.text(value + 8, y, str(int(value)), va="center", fontsize=10)
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Competition coverage", "presentation/report", "Player snapshot counts by competition/season.")


def role_distribution(stem: str, players: pd.DataFrame) -> dict[str, object]:
    counts = players["role_group"].value_counts().rename_axis("role").reset_index(name="snapshots").sort_values("snapshots")
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.barh(counts["role"].str.title(), counts["snapshots"], color=[role_color(r) for r in counts["role"]])
    ax.set_xlabel("Player snapshots")
    add_title(ax, "Role-group coverage", "Outfield roles used for the stable clustering")
    for y, value in enumerate(counts["snapshots"]):
        ax.text(value + 10, y, f"{int(value):,}", va="center", fontsize=11)
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Role-group coverage", "presentation/report", "Snapshot counts for defender/midfielder/attacker groups.")


def named_player_map(stem: str, players: pd.DataFrame, title: str, label_mode: str = "short") -> tuple[dict[str, object], dict[str, object]]:
    selected = find_famous(players, 14 if label_mode == "snapshot" else 9)
    if label_mode == "snapshot":
        selected["label"] = selected["plot_label"] + "\n" + selected["team_name_clean"] + ", " + selected["season_label"].astype(str)
    else:
        selected["label"] = selected["plot_label"]
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    scatter_background(ax, players, alpha=0.14, size=20)
    add_centres(ax, players)
    ax.scatter(selected["pca_1"], selected["pca_2"], s=120, color="#111111", edgecolor="white", linewidth=1.3, zorder=7)
    _, label_info = repel_annotations(ax, selected, "pca_1", "pca_2", "label", fontsize=10 if label_mode == "short" else 8)
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    add_title(ax, title, "Background points are player snapshots; black points are selected examples")
    ax.legend(frameon=False, loc="lower right", ncol=3)
    add_footnote(fig, "PCA is a 2D summary, not the full clustering space. Labels are selected examples.")
    save_final_figure(fig, stem)
    entry = manifest_entry(stem, SCRIPT_NAME, title, "presentation/report", "High-contrast named-player archetype PCA with label repulsion.")
    label_info["plot"] = stem
    return entry, label_info


def representative_archetypes(stem: str, players: pd.DataFrame) -> tuple[dict[str, object], dict[str, object]]:
    centres = players.groupby(["final_manual_label_clean", "role_group"], as_index=False)[["pca_1", "pca_2"]].mean()
    reps = []
    for _, centre in centres.iterrows():
        group = players[players["final_manual_label_clean"].eq(centre["final_manual_label_clean"])].copy()
        group["distance"] = ((group["pca_1"] - centre["pca_1"]) ** 2 + (group["pca_2"] - centre["pca_2"]) ** 2) ** 0.5
        best = group.sort_values("distance").iloc[0]
        reps.append(
            {
                "pca_1": best["pca_1"],
                "pca_2": best["pca_2"],
                "role_group": best["role_group"],
                "label": wrap_text(centre["final_manual_label_clean"], 16),
            }
        )
    reps_df = pd.DataFrame(reps)
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    scatter_background(ax, players, alpha=0.08, size=16)
    reps_df = reps_df.sort_values(["role_group", "label"]).reset_index(drop=True)
    ax.scatter(reps_df["pca_1"], reps_df["pca_2"], s=120, color=[role_color(r) for r in reps_df["role_group"]], edgecolor="white", linewidth=1.1, zorder=6)
    for idx, row in reps_df.iterrows():
        ax.text(row["pca_1"], row["pca_2"], str(idx + 1), ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=7)
    legend_text = "\n".join(f"{idx + 1}. {row['label'].replace(chr(10), ' ')}" for idx, row in reps_df.iterrows())
    ax.text(1.02, 1.0, legend_text, transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color="#222222")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    add_title(ax, "One representative per archetype", "Representative snapshots sit near each archetype centre")
    ax.legend(frameon=False, loc="lower right")
    add_footnote(fig, "Representatives explain profile shape, not player quality.")
    save_final_figure(fig, stem)
    entry = manifest_entry(stem, SCRIPT_NAME, "One representative per archetype", "presentation/report", "Representative archetype PCA with label repulsion.")
    label_info = {
        "label_strategy": "numbered_points_side_legend",
        "label_count": len(reps_df),
        "overlap_pairs_before": 0,
        "overlap_pairs_after": 0,
    }
    label_info["plot"] = stem
    return entry, label_info


def archetype_heatmap(stem: str) -> dict[str, object]:
    z = pd.read_csv(ZSCORES)
    summary = pd.read_csv(PROJECT_ROOT / "outputs" / "final_report" / "tables" / "final_wyscout_archetype_summary.csv")
    role_map = summary.set_index("final_manual_label")["role_group"].to_dict()
    features = [
        "passes_per90",
        "pass_completion_rate",
        "key_passes_per90",
        "crosses_per90",
        "long_passes_per90",
        "shots_per90",
        "goals_per90",
        "creative_activity_p90",
        "offensive_duels_per90",
        "defensive_duels_per90",
        "tackles_per90",
        "interceptions_per90",
        "clearances_per90",
        "ball_winning_p90",
        "duel_success_rate",
    ]
    z = z[z["feature"].isin(features)].copy()
    pivot = z.pivot(index="final_manual_label", columns="feature", values="z_score")
    labels = summary.sort_values(["role_group", "final_manual_label"])["final_manual_label"].tolist()
    pivot = pivot.reindex(labels)[features]
    role_order = [role_map.get(label, "") for label in pivot.index]
    role_tags = [{"archetype": label, "role_group": role_map.get(label, ""), "role_tag": role_map.get(label, "")[:3].upper()} for label in pivot.index]
    pd.DataFrame(role_tags).to_csv(HEATMAP_META, index=False)

    fig = plt.figure(figsize=SLIDE_SIZE)
    grid = fig.add_gridspec(1, 2, width_ratios=[0.22, 5.4], wspace=0.03)
    strip_ax = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[0, 1])
    values = pivot.clip(-2.5, 2.5).values
    im = ax.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([wrap_text(label, 28) for label in pivot.index], fontsize=8)
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels([wrap_text(short_feature_label(f), 13) for f in features], rotation=35, ha="right", fontsize=9)
    ax.grid(False)
    for idx in range(len(pivot.index) + 1):
        ax.axhline(idx - 0.5, color="white", lw=0.45)
    for idx in range(len(features) + 1):
        ax.axvline(idx - 0.5, color="white", lw=0.45)
    role_changes = [i for i in range(1, len(role_order)) if role_order[i] != role_order[i - 1]]
    for change in role_changes:
        ax.axhline(change - 0.5, color="#222222", lw=1.4)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("Feature z-score")
    add_title(ax, "Archetype feature matrix", "Role strip shows attacker / midfielder / defender families")

    strip_values = np.arange(len(pivot.index)).reshape(-1, 1)
    strip_colors = [role_color(role) for role in role_order]
    for i, color in enumerate(strip_colors):
        strip_ax.add_patch(plt.Rectangle((0, i - 0.5), 1, 1, color=color))
        strip_ax.text(0.5, i, role_order[i][:3].upper(), ha="center", va="center", fontsize=7, color="white", fontweight="bold")
    strip_ax.set_xlim(0, 1)
    strip_ax.set_ylim(len(pivot.index) - 0.5, -0.5)
    strip_ax.axis("off")
    add_footnote(fig, "Blue means below-average for that feature; red means above-average. Role tags group the frozen outfield archetypes.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Archetype feature matrix", "presentation/report", "Heatmap with role-family strip and grouped archetype rows.", "Feature values are z-scores.")


def goalkeeper_summary(stem: str) -> dict[str, object]:
    gk = pd.read_csv(GK_SUMMARY)
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    y = np.arange(len(gk))
    ax.barh(y - 0.18, gk["players"], height=0.32, color=ROLE_COLORS["goalkeeper"], label="Snapshots")
    ax2 = ax.twiny()
    ax2.barh(y + 0.18, gk["avg_minutes"], height=0.32, color=PALETTE["green"], label="Avg minutes")
    ax.set_yticks(y)
    ax.set_yticklabels([wrap_text(v, 28) for v in gk["final_gk_label"]])
    ax.set_xlabel("Goalkeeper snapshots")
    ax2.set_xlabel("Average minutes")
    add_title(ax, "Goalkeeper archetypes", "Separate distribution-profile extension")
    add_footnote(fig, "Public Wyscout data lacks shot-stopping quality, so GK profiles are distribution-focused.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Goalkeeper archetypes", "presentation/report", "Clean GK summary with counts and average minutes.", "Distribution profile only.")


def formation_fit(stem: str) -> dict[str, object]:
    data = pd.read_csv(FORMATION_FIT)
    data = data[data["squad"].astype(str).str.contains("available_data_starting_xi", na=False)].sort_values("fit_score")
    best = data["fit_score"].max()
    colors = [PALETTE["green"] if abs(v - best) < 1e-9 else PALETTE["blue"] for v in data["fit_score"]]
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.barh(data["formation"], data["fit_score"], color=colors)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Role-slot fit score")
    add_title(ax, "Formation role-slot fit", "Diagnostic only: which common shape fits the available role mix?")
    for y, value in enumerate(data["fit_score"]):
        label = f"{value:.2f}" + (" tied best" if abs(value - best) < 1e-9 else "")
        ax.text(value + 0.015, y, label, va="center", fontsize=10)
    add_footnote(fig, "This is not a tactical or coach model; it only checks role-slot coverage.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Formation role-slot fit", "presentation/report", "Formation fit bar chart with tied best marked.", "Diagnostic only.")


def squad_balance(stem: str) -> dict[str, object]:
    model = pd.read_csv(SQUAD_TEMPLATE)
    balanced = pd.read_csv(PROJECT_ROOT / "outputs" / "archive" / "20260515_212451" / "tables" / "squad_template_balanced.csv")
    rows = []
    for name, data in [("Balanced", balanced), ("Model-informed", model)]:
        subset = data[data["role_group"].isin(["defender", "midfielder", "attacker"])]
        grouped = subset.groupby("role_group", as_index=False)["target_minutes_share"].sum()
        grouped["template"] = name
        rows.append(grouped)
    data = pd.concat(rows, ignore_index=True)
    pivot = data.pivot(index="role_group", columns="template", values="target_minutes_share").reindex(["defender", "midfielder", "attacker"])
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    x = np.arange(len(pivot))
    width = 0.34
    ax.bar(x - width / 2, pivot["Balanced"], width, color="#9A9A9A", label="Balanced")
    ax.bar(x + width / 2, pivot["Model-informed"], width, color=PALETTE["blue"], label="Model-informed")
    ax.set_xticks(x)
    ax.set_xticklabels([v.title() for v in pivot.index])
    ax.set_ylabel("Target minutes share")
    add_title(ax, "Squad-template role balance", "Outfield-only comparison: balanced vs model-informed template")
    ax.legend(frameon=False)
    add_footnote(fig, "Goalkeepers are handled separately to avoid an empty GK category.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Squad-template role balance", "presentation/report", "Outfield role balance chart.", "Diagnostic only.")


def feature_importance(stem: str) -> dict[str, object]:
    data = pd.read_csv(FEATURE_IMPORTANCE).sort_values("top_10_rate", ascending=False).head(12).sort_values("top_10_rate")
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.barh(data["feature"].map(short_feature_label), data["top_10_rate"], color=PALETTE["blue"])
    ax.set_xlabel("Share of robustness runs where feature was top-10")
    add_title(ax, "Stable team-composition features", "Features that repeatedly matter across robustness checks")
    for y, value in enumerate(data["top_10_rate"]):
        ax.text(value + 0.015, y, f"{value:.2f}", va="center", fontsize=10)
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Stable team-composition features", "presentation/report", "Feature stability bar chart.")


def model_comparison(stem: str) -> dict[str, object]:
    data = pd.read_csv(TEAM_RESULTS)
    data = data[data["target"].eq("points_per_match") & data["validation"].eq("leave_one_competition_out")].copy()
    order = ["baseline_mean", "ridge", "elasticnet", "random_forest", "gradient_boosting"]
    data["order"] = data["model"].map({m: i for i, m in enumerate(order)})
    data = data.sort_values("order")
    data["label"] = data["model"].map(MODEL_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=SLIDE_SIZE)
    colors = ["#9A9A9A" if m == "baseline_mean" else PALETTE["blue"] for m in data["model"]]
    axes[0].barh(data["label"], data["mae"], color=colors)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("MAE (lower is better)")
    add_title(axes[0], "Prediction error")
    for y, v in enumerate(data["mae"]):
        axes[0].text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=10)
    r2_colors = ["#9A9A9A" if m == "baseline_mean" else PALETTE["green"] for m in data["model"]]
    axes[1].barh(data["label"], data["r2"], color=r2_colors)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="#333333", lw=0.8)
    axes[1].set_xlabel("R² (higher is better)")
    add_title(axes[1], "Explained variation")
    for y, v in enumerate(data["r2"]):
        axes[1].text(v + 0.015, y, f"{v:.3f}", va="center", fontsize=10)
    fig.suptitle("Team-success model beats baseline", x=0.01, y=1.02, ha="left", fontsize=22, fontweight="bold")
    add_footnote(fig, "Leave-One-Competition-Out validation on domestic team-season rows.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Team-success model beats baseline", "presentation/report", "MAE and R² model comparison.")


def predicted_actual(stem: str) -> tuple[dict[str, object], dict[str, object]]:
    data = pd.read_csv(RESIDUALS)
    data = data[data["target"].eq("points_per_match") & data["validation"].eq("leave_one_competition_out") & data["model"].eq("random_forest")].copy()
    data["team_name"] = data["team_name"].map(decode_escaped_unicode)
    data = add_team_snapshot_labels(data)
    labels = data.sort_values("abs_error", ascending=False).head(7).copy()
    labels["label"] = labels["team_snapshot_label"]
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    for comp, group in data.groupby("competition_label"):
        ax.scatter(group["actual"], group["predicted"], s=44, alpha=0.78, label=comp, edgecolor="white", linewidth=0.4)
    lo = min(data["actual"].min(), data["predicted"].min()) - 0.05
    hi = max(data["actual"].max(), data["predicted"].max()) + 0.05
    ax.plot([lo, hi], [lo, hi], "--", color="#222222", lw=1.2)
    _, label_info = repel_annotations(ax, labels, "actual", "predicted", "label", fontsize=9)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual points per match")
    ax.set_ylabel("Predicted points per match")
    add_title(ax, "Predicted vs actual team success", "Largest residual team-season snapshots are labelled")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    add_footnote(fig, "Random Forest, Leave-One-Competition-Out validation. Team labels are team-season snapshots.")
    save_final_figure(fig, stem)
    entry = manifest_entry(stem, SCRIPT_NAME, "Predicted vs actual team success", "presentation/report", "Scatter with largest residual team-season labels.")
    label_info["plot"] = stem
    return entry, label_info


def top_bottom(stem: str) -> dict[str, object]:
    data = pd.read_csv(TOP_BOTTOM)[["feature", "top_minus_bottom"]].drop_duplicates()
    data["abs_delta"] = data["top_minus_bottom"].abs()
    plot = data.sort_values("abs_delta", ascending=False).head(12).sort_values("top_minus_bottom")
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    colors = [PALETTE["vermillion"] if v > 0 else PALETTE["blue"] for v in plot["top_minus_bottom"]]
    ax.barh(plot["feature"].map(short_feature_label), plot["top_minus_bottom"], color=colors)
    ax.axvline(0, color="#222222", lw=0.9)
    ax.set_xlabel("Top-quartile minus bottom-quartile share")
    add_title(ax, "Stronger vs weaker team profiles", "Archetype-composition differences, not causal claims")
    add_footnote(fig, "Descriptive association only: a role difference does not prove a transfer effect.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Stronger vs weaker team profiles", "presentation/report", "Top-vs-bottom team archetype differences.", "Descriptive only.")


def feature_families(stem: str) -> dict[str, object]:
    data = pd.read_csv(FEATURE_FAMILY)
    summary = data.groupby("feature_family", as_index=False).size().rename(columns={"size": "feature_count"}).sort_values("feature_count")
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.barh(summary["feature_family"], summary["feature_count"], color=PALETTE["blue"])
    ax.set_xlabel("Feature columns")
    add_title(ax, "Stable feature families", "What the event aggregation measures")
    for y, v in enumerate(summary["feature_count"]):
        ax.text(v + 0.3, y, str(int(v)), va="center", fontsize=10)
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Stable feature families", "presentation/report", "Feature-family overview.")


def statsbomb_validation(stem: str) -> tuple[dict[str, object], dict[str, object]]:
    matches = pd.read_csv(STATSBOMB_MATCHES)
    named = pd.read_csv(PROJECT_ROOT / "outputs" / "statsbomb_overlap_improvement" / "tables" / "enhanced_named_player_validation.csv")
    conf = pd.read_csv(STATSBOMB_CONF)
    fig, axes = plt.subplots(1, 2, figsize=SLIDE_SIZE)
    color_map = {"high": PALETTE["green"], "medium": PALETTE["orange"], "low": PALETTE["vermillion"]}
    for confidence, group in matches.groupby("confidence"):
        axes[0].scatter(group["projection_x"], group["projection_y"], s=22, alpha=0.40, color=color_map.get(confidence, PALETTE["grey"]), label=str(confidence).title())
    named_rows = []
    for requested in named.loc[named["found"].eq(True), "requested_player"].astype(str):
        parts = normalize_name(requested).split()
        mask = pd.Series(True, index=matches.index)
        search = matches["player_name"].map(normalize_name)
        for part in parts:
            mask &= search.str.contains(rf"(?<![a-z0-9]){part}(?![a-z0-9])", regex=True, na=False)
        subset = matches[mask].copy()
        if not subset.empty:
            row = subset.sort_values("minutes", ascending=False).iloc[0].to_dict()
            row["requested_player"] = requested
            named_rows.append(row)
    named_points = pd.DataFrame(named_rows).head(8)
    if not named_points.empty:
        named_points["label"] = named_points["requested_player"]
        axes[0].scatter(named_points["projection_x"], named_points["projection_y"], s=70, color="#111111", edgecolor="white", linewidth=1.0, zorder=6)
        _, label_info = repel_annotations(axes[0], named_points, "projection_x", "projection_y", "label", fontsize=8)
    else:
        label_info = {"label_strategy": "no_named_statsbomb_points_found", "label_count": 0, "overlap_pairs_before": 0, "overlap_pairs_after": 0}
    add_title(axes[0], "StatsBomb validation map", "Enhanced external snapshots assigned to Wyscout archetypes")
    axes[0].set_xlabel("Projection x")
    axes[0].set_ylabel("Projection y")
    axes[0].legend(frameon=False)

    stages = conf["stage"].str.replace("phase13_expanded", "Expanded").str.replace("phase13_2_enhanced", "Enhanced")
    bottom = np.zeros(len(conf))
    for col, label in [("confidence_high", "High"), ("confidence_medium", "Medium"), ("confidence_low", "Low")]:
        axes[1].bar(stages, conf[col], bottom=bottom, label=label, color=color_map[label.lower()])
        bottom += conf[col].values
    add_title(axes[1], "Assignment confidence", "Feature overlap improved from 17 to 48")
    axes[1].set_ylabel("Player snapshots")
    axes[1].legend(frameon=False)
    add_footnote(fig, "StatsBomb is external validation only; enhanced features include proxy-derived overlap.")
    save_final_figure(fig, stem)
    entry = manifest_entry(stem, SCRIPT_NAME, "StatsBomb validation", "appendix/presentation", "Enhanced StatsBomb projection and confidence comparison.")
    label_info["plot"] = stem
    return entry, label_info


def action_value_comparison(stem: str) -> dict[str, object]:
    data = pd.read_csv(ACTION_RESULTS)
    data = data[data["target"].eq("points_per_match") & data["validation"].eq("leave_one_competition_out") & data["model"].eq("random_forest")].copy()
    best = data.sort_values("r2", ascending=False).drop_duplicates("setup").head(8)
    best["setup_label"] = best["setup"].str.replace("_", " ").str.title()
    best = best.sort_values("r2")
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.barh(best["setup_label"], best["r2"], color=PALETTE["purple"])
    ax.set_xlabel("Leave-One-Competition-Out R²")
    add_title(ax, "Action-value extension", "Soft value profiles improve association, but stay appendix")
    for y, v in enumerate(best["r2"]):
        ax.text(v + 0.012, y, f"{v:.3f}", va="center", fontsize=10)
    add_footnote(fig, "Appendix result; it does not replace the stable 18 hard archetypes.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Action-value extension", "appendix/presentation", "Action-value team-success comparison.")


def xt_grid(stem: str) -> dict[str, object]:
    xt = pd.read_csv(XT_GRID)
    xt = xt[xt["grid_name"].eq("12x8")].copy()
    pivot = xt.pivot(index="y_bin", columns="x_bin", values="xt_value").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(range(1, pivot.shape[1] + 1))
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(range(pivot.shape[0], 0, -1))
    ax.set_xlabel("Pitch length zone -> attacking goal")
    ax.set_ylabel("Pitch width zone")
    add_title(ax, "Expected Threat grid", "12x8 xT/action-value appendix model")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("xT value")
    add_footnote(fig, "Interpretable public-data xT approximation; not a causal player-value proof.")
    save_final_figure(fig, stem)
    return manifest_entry(stem, SCRIPT_NAME, "Expected Threat grid", "appendix/presentation", "xT grid heatmap.")


def write_readme(rows: list[dict[str, object]], archived: Path | None) -> None:
    text = [
        "# Final Plot Package",
        "",
        "`outputs/final_plots/` is the single export folder for final presentation-ready figures.",
        "",
        "- `png/`: every final figure as PNG.",
        "- `pdf/`: vector-friendly report versions.",
        "- `svg/`: editable vector versions for generated figures.",
        "- `presentation/`: PNG copies named for slide use.",
        "- `archive/`: previous final-plot packages moved here before rebuild.",
        "",
        f"Previous package archived: `{archived.relative_to(PROJECT_ROOT).as_posix() if archived else 'none'}`.",
        "",
        "## Figures",
        "",
    ]
    for row in rows:
        text.append(f"- `{row['filename']}`: {row['plot_title']} ({row['intended_use']}).")
    (FINAL_PLOTS_DIR / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main() -> None:
    validate_inputs_before_rebuild()
    archived = prepare_final_plot_dirs(archive_existing=True)
    set_project_plot_style()
    players = load_players()
    rows: list[dict[str, object]] = []
    label_reports: list[dict[str, object]] = []

    rows.append(data_usage_layers("slide01_data_usage"))
    rows.append(pipeline("slide02_pipeline"))
    rows.append(dataset_overview("slide03_dataset_overview"))
    rows.append(competition_coverage("slide04_competition_coverage", players))
    rows.append(role_distribution("slide05_role_group_distribution", players))
    entry, label_info = named_player_map("slide06_named_player_archetypes", players, "Named-player archetype map", "short")
    rows.append(entry)
    label_reports.append(label_info)
    entry, label_info = named_player_map("slide07_frozen_archetypes_named_snapshots", players, "Frozen archetypes with player snapshots", "snapshot")
    rows.append(entry)
    label_reports.append(label_info)
    rows.append(archetype_heatmap("slide08_archetype_feature_matrix"))
    entry, label_info = representative_archetypes("slide09_representative_archetypes", players)
    rows.append(entry)
    label_reports.append(label_info)
    rows.append(goalkeeper_summary("slide10_goalkeeper_summary"))
    rows.append(formation_fit("slide11_formation_fit"))
    rows.append(squad_balance("slide12_squad_template_balance"))
    rows.append(feature_importance("slide13_stable_team_composition_features"))
    rows.append(model_comparison("slide14_model_beats_baseline"))
    entry, label_info = predicted_actual("slide15_predicted_vs_actual_team_success")
    rows.append(entry)
    label_reports.append(label_info)
    rows.append(top_bottom("slide16_top_bottom_archetype_differences"))
    rows.append(feature_families("slide17_feature_families"))
    entry, label_info = statsbomb_validation("slide18_statsbomb_validation")
    rows.append(entry)
    label_reports.append(label_info)
    rows.append(action_value_comparison("slide19_action_value_model_comparison"))
    rows.append(xt_grid("slide20_xt_grid_action_value"))

    pd.DataFrame(label_reports).to_csv(LABEL_REPORT, index=False)
    write_manifest(rows)
    write_readme(rows, archived)
    print(f"Final plot package built with {len(rows)} figures. Archived previous package: {archived if archived else 'none'}.")


if __name__ == "__main__":
    main()
