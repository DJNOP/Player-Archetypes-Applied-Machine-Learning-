import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, LATEST_FIGURES_DIR, LATEST_TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.squad_templates import (  # noqa: E402
    build_archetype_role_mapping,
    build_successful_squad_templates,
    role_balance_table,
    write_archetype_mapping_doc,
)


COMPOSITION_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_archetype_composition_wyscout.csv"
SUCCESS_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_success_wyscout.csv"
PLAYERS_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_labeled_wyscout.csv"
LABEL_MAPPING_PATH = LATEST_TABLES_DIR / "final_manual_archetype_label_mapping.csv"
STABILITY_PATH = LATEST_TABLES_DIR / "team_success_feature_importance_stability.csv"
TOP_BOTTOM_PATH = LATEST_TABLES_DIR / "top_bottom_archetype_comparison.csv"


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    composition = read_required_csv(COMPOSITION_PATH)
    _ = read_required_csv(SUCCESS_PATH)
    players = read_required_csv(PLAYERS_PATH)
    label_mapping = load_label_mapping(players)
    stability = read_optional_csv(STABILITY_PATH)
    top_bottom = read_optional_csv(TOP_BOTTOM_PATH)

    role_mapping = build_archetype_role_mapping(label_mapping)
    role_mapping.to_csv(LATEST_TABLES_DIR / "archetype_squad_role_mapping.csv", index=False)
    write_archetype_mapping_doc(role_mapping, DOCS_DIR / "SQUAD_TEMPLATE_ARCHETYPE_MAPPING.md")

    templates = build_successful_squad_templates(
        composition=composition,
        role_mapping=role_mapping,
        stability=stability,
        top_bottom=top_bottom,
    )
    templates["top_quartile"].to_csv(LATEST_TABLES_DIR / "squad_template_top_quartile.csv", index=False)
    templates["model_informed"].to_csv(LATEST_TABLES_DIR / "squad_template_model_informed.csv", index=False)
    templates["balanced"].to_csv(LATEST_TABLES_DIR / "squad_template_balanced.csv", index=False)

    plot_template_heatmap(templates, LATEST_FIGURES_DIR / "squad_template_archetype_shares.png")
    plot_template_comparison(templates, LATEST_FIGURES_DIR / "squad_template_comparison.png")
    plot_role_balance(templates, LATEST_FIGURES_DIR / "squad_role_balance.png")

    model = templates["model_informed"].sort_values("target_minutes_share", ascending=False).head(5)
    print("Successful squad templates built.\n")
    print("Templates: top_quartile, model_informed, balanced")
    print("Top model-informed archetype shares:")
    for _, row in model.iterrows():
        print(f"- {row['final_manual_label']}: {row['target_minutes_share']:.3f}")
    print(f"Saved templates to: {LATEST_TABLES_DIR}")


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input: {path}")
    return pd.read_csv(path)


def read_optional_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def load_label_mapping(players: pd.DataFrame) -> pd.DataFrame:
    if LABEL_MAPPING_PATH.exists():
        return pd.read_csv(LABEL_MAPPING_PATH)
    required = {"final_archetype_id", "final_manual_label"}
    missing = sorted(required - set(players.columns))
    if missing:
        raise ValueError(f"Cannot infer label mapping from player table, missing: {missing}")
    return players[["final_archetype_id", "final_manual_label", "label_status"]].drop_duplicates().sort_values("final_archetype_id")


def template_matrix(templates: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for template_name, template in templates.items():
        for _, row in template.iterrows():
            rows.append(
                {
                    "template": template_name,
                    "final_manual_label": row["final_manual_label"],
                    "target_minutes_share": row["target_minutes_share"],
                }
            )
    return pd.DataFrame(rows)


def plot_template_heatmap(templates: dict[str, pd.DataFrame], path: Path) -> None:
    matrix = template_matrix(templates).pivot(
        index="final_manual_label",
        columns="template",
        values="target_minutes_share",
    )
    matrix = matrix[["top_quartile", "model_informed", "balanced"]]
    fig, axis = plt.subplots(figsize=(8, 9))
    image = axis.imshow(matrix.values, aspect="auto", cmap="YlGnBu")
    axis.set_xticks(range(len(matrix.columns)))
    axis.set_xticklabels([label.replace("_", " ") for label in matrix.columns], rotation=25, ha="right")
    axis.set_yticks(range(len(matrix.index)))
    axis.set_yticklabels(matrix.index, fontsize=7)
    axis.set_title("Squad Template Archetype Minute Shares")
    fig.colorbar(image, ax=axis, label="target minute share")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_template_comparison(templates: dict[str, pd.DataFrame], path: Path) -> None:
    model = templates["model_informed"].sort_values("target_minutes_share", ascending=False).head(12)
    labels = model["final_manual_label"].tolist()
    x = np.arange(len(labels))
    width = 0.26
    fig, axis = plt.subplots(figsize=(12, 6))
    for offset, template_name in zip([-width, 0, width], ["top_quartile", "model_informed", "balanced"]):
        template = templates[template_name].set_index("final_manual_label")
        values = [template.loc[label, "target_minutes_share"] for label in labels]
        axis.bar(x + offset, values, width=width, label=template_name.replace("_", " "))
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axis.set_ylabel("Target minute share")
    axis.set_title("Template Comparison: Highest Model-Informed Archetypes")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_role_balance(templates: dict[str, pd.DataFrame], path: Path) -> None:
    balance = role_balance_table(templates)
    pivot = balance.pivot(index="template", columns="role_group", values="target_minutes_share").fillna(0.0)
    pivot = pivot.reindex(["top_quartile", "model_informed", "balanced"])
    fig, axis = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(pivot))
    colors = {"defender": "#4c78a8", "midfielder": "#59a14f", "attacker": "#f28e2b"}
    for role in ["defender", "midfielder", "attacker"]:
        values = pivot[role] if role in pivot.columns else np.zeros(len(pivot))
        axis.bar(pivot.index, values, bottom=bottom, label=role, color=colors.get(role))
        bottom += values
    axis.set_ylim(0, 1)
    axis.set_ylabel("Target minute share")
    axis.set_title("Squad Template Role Balance")
    axis.legend()
    axis.set_xticks(range(len(pivot.index)))
    axis.set_xticklabels([label.replace("_", " ") for label in pivot.index], rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
