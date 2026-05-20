from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.final_plot_cleanup import add_note, role_color, set_clean_style, wrap_label  # noqa: E402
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


MODEL_TEMPLATE = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "squad_template_model_informed.csv"
BALANCED_TEMPLATE = PROJECT_ROOT / "outputs" / "latest" / "tables" / "squad_template_balanced_with_gk.csv"
BALANCED_FALLBACK = PROJECT_ROOT / "outputs" / "archive" / "20260515_212451" / "tables" / "squad_template_balanced.csv"
FORMATION_SOURCE = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "formation_fit_scores_available_data.csv"
GK_SUMMARY = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "goalkeeper_archetype_summary.csv"
GK_ZSCORES = PROJECT_ROOT / "outputs" / "archive" / "20260515_212451" / "tables" / "goalkeeper_archetype_feature_zscores.csv"
GK_TABLE_OUT = LATEST_TABLES_DIR / "table_goalkeeper_archetypes_v2.csv"


def load_role_balance() -> pd.DataFrame:
    model = pd.read_csv(MODEL_TEMPLATE)
    balanced_path = BALANCED_TEMPLATE if BALANCED_TEMPLATE.exists() else BALANCED_FALLBACK
    balanced = pd.read_csv(balanced_path)
    rows = []
    for name, data in [("Model-informed", model), ("Balanced", balanced)]:
        subset = data[data["role_group"].isin(["defender", "midfielder", "attacker"])].copy()
        grouped = subset.groupby("role_group", as_index=False)["target_minutes_share"].sum()
        grouped["template"] = name
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True)


def squad_template_plot() -> list[Path]:
    data = load_role_balance()
    roles = ["defender", "midfielder", "attacker"]
    pivot = data.pivot(index="role_group", columns="template", values="target_minutes_share").reindex(roles).fillna(0)
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    x = range(len(pivot))
    width = 0.36
    ax.bar([i - width / 2 for i in x], pivot.get("Balanced", 0), width=width, label="Balanced", color="#999999")
    ax.bar([i + width / 2 for i in x], pivot.get("Model-informed", 0), width=width, label="Model-informed", color="#4c78a8")
    ax.set_xticks(list(x))
    ax.set_xticklabels([role.title() for role in roles])
    ax.set_ylabel("Target minutes share")
    ax.set_title("Outfield squad-template role balance", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    add_note(fig, "Outfield-only chart. Goalkeeper slots are handled separately to avoid an empty GK axis.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig08_squad_template_balance_v2")


def formation_plot() -> list[Path]:
    data = pd.read_csv(FORMATION_SOURCE)
    if "squad" in data.columns:
        data = data[data["squad"].astype(str).str.contains("available_data_starting_xi", case=False, na=False)].copy()
    data = data.sort_values("fit_score")
    best = data["fit_score"].max()
    colors = ["#59a14f" if abs(value - best) < 1e-9 else "#4c78a8" for value in data["fit_score"]]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ypos = list(range(len(data)))
    ax.barh(ypos, data["fit_score"], color=colors)
    ax.set_yticks(ypos)
    ax.set_yticklabels(data["formation"])
    ax.set_xlim(0, 1.08)
    for y, (_, row) in enumerate(data.iterrows()):
        label = f"{row['fit_score']:.2f}"
        if abs(row["fit_score"] - best) < 1e-9:
            label += "  tied best"
        ax.text(row["fit_score"] + 0.015, y, label, va="center", fontsize=8)
    ax.set_xlabel("Role-slot fit score")
    ax.set_title("Formation role-slot fit", loc="left", fontweight="bold")
    add_note(fig, "Diagnostic only: this checks role-slot balance, not tactics, coaching, or causal formation effects.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig09_formation_fit_scores_v2")


def goalkeeper_outputs() -> list[Path]:
    summary = pd.read_csv(GK_SUMMARY)
    table = pd.DataFrame(
        {
            "GK archetype": summary["final_gk_label"],
            "Count": summary["players"].astype(int),
            "Avg minutes": summary["avg_minutes"].round(0).astype(int),
            "Key distribution features": summary["top_features"],
            "Limitation": "Distribution-focused only; public data lacks shot-stopping quality.",
        }
    )
    table.to_csv(GK_TABLE_OUT, index=False)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    y = range(len(table))
    ax.barh([i - 0.18 for i in y], table["Count"], height=0.32, label="Count", color="#4c78a8")
    ax2 = ax.twiny()
    ax2.barh([i + 0.18 for i in y], table["Avg minutes"], height=0.32, label="Avg minutes", color="#59a14f")
    ax.set_yticks(list(y))
    ax.set_yticklabels([wrap_label(v, 28) for v in table["GK archetype"]])
    ax.set_xlabel("Player snapshots")
    ax2.set_xlabel("Average minutes")
    ax.set_title("Goalkeeper archetype summary", loc="left", fontweight="bold")
    add_note(fig, "GK archetypes use distribution/event profile features; shot-stopping is not available in the public data.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig10_goalkeeper_archetypes_v2")


def slide_squad_tactics() -> list[Path]:
    balance = load_role_balance()
    formation = pd.read_csv(FORMATION_SOURCE)
    formation = formation[formation["squad"].astype(str).str.contains("available_data_starting_xi", case=False, na=False)].copy()
    gk = pd.read_csv(GK_SUMMARY)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    pivot = balance.pivot(index="role_group", columns="template", values="target_minutes_share").reindex(["defender", "midfielder", "attacker"]).fillna(0)
    pivot.plot(kind="bar", ax=axes[0], color=["#999999", "#4c78a8"], legend=False)
    axes[0].set_title("Squad balance", loc="left", fontweight="bold")
    axes[0].set_ylabel("Minutes share")
    axes[0].tick_params(axis="x", rotation=0)

    form = formation.sort_values("fit_score").tail(4)
    colors = ["#59a14f" if abs(v - form["fit_score"].max()) < 1e-9 else "#4c78a8" for v in form["fit_score"]]
    axes[1].barh(form["formation"], form["fit_score"], color=colors)
    axes[1].set_title("Formation fit", loc="left", fontweight="bold")
    axes[1].set_xlabel("Role-slot score")

    axes[2].barh(gk["final_gk_label"].map(lambda value: wrap_label(value, 20)), gk["players"], color="#7570b3")
    axes[2].set_title("Goalkeepers", loc="left", fontweight="bold")
    axes[2].set_xlabel("Snapshots")
    add_note(fig, "These are squad/role diagnostics, not a coach model or transfer guarantee.")
    return save_latest_figure(fig, LATEST_PRESENTATION_DIR, "slide_squad_and_tactics")


def main() -> None:
    ensure_latest_dirs()
    set_clean_style()
    rows = []
    squad_paths = squad_template_plot()
    formation_paths = formation_plot()
    gk_paths = goalkeeper_outputs()
    slide_paths = slide_squad_tactics()
    rows += figure_manifest_rows(squad_paths, MODEL_TEMPLATE, "main_report", "Use in report", "Outfield squad-template role balance v2.", "Goalkeepers handled separately.")
    rows += figure_manifest_rows(formation_paths, FORMATION_SOURCE, "main_report", "Use in report", "Formation role-slot diagnostic v2.", "Not a tactical/coach model.")
    rows += figure_manifest_rows(gk_paths, GK_SUMMARY, "main_report", "Use in report", "Goalkeeper archetype summary v2.", "No shot-stopping data.")
    rows += figure_manifest_rows(slide_paths, MODEL_TEMPLATE, "presentation", "Use in slides", "Squad and tactics summary slide.", "Diagnostic only.")
    rows.append(manifest_row(GK_SUMMARY, GK_TABLE_OUT, "csv", "main_report_table", "Clean GK archetype table v2.", "No shot-stopping data."))
    append_latest_manifest(rows)
    print("Squad/tactical v2 visuals created.")


if __name__ == "__main__":
    main()

