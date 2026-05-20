from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.final_plot_cleanup import add_note, set_clean_style  # noqa: E402
from src.latest_outputs import (  # noqa: E402
    LATEST_DIR,
    LATEST_FIGURES_DIR,
    LATEST_PRESENTATION_DIR,
    LATEST_REPORTS_DIR,
    append_latest_manifest,
    ensure_latest_dirs,
    figure_manifest_rows,
    manifest_row,
    save_latest_figure,
)


README = LATEST_DIR / "README_LATEST.md"
SELECTION_DOC = PROJECT_ROOT / "docs" / "deliverables" / "LATEST_OUTPUT_SELECTION.md"


def backup_before_update(path: Path) -> None:
    if not path.exists():
        return
    backup_dir = path.parent / "archive_phase155"
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(path, backup_dir / f"{path.stem}_{timestamp}{path.suffix}")


def draw_layers(output_dir: Path, stem: str, presentation: bool = False) -> list[Path]:
    layers = [
        ("Raw events", "one row per action\npasses, shots, duels, tackles"),
        ("Player snapshots", "aggregate events per\nplayer-team-season"),
        ("Archetypes", "cluster outfield\nplayer snapshots"),
        ("Team snapshots", "aggregate archetype\nminutes per team-season"),
        ("Team-success model", "model points per match\nand validate robustness"),
    ]
    fig, ax = plt.subplots(figsize=(12.2 if presentation else 10.8, 4.2))
    ax.axis("off")
    x_positions = list(range(len(layers)))
    colors = ["#f3f6fb", "#edf7f2", "#fff5e6", "#f2eef7", "#f7eeee"]
    edge_colors = ["#4c78a8", "#59a14f", "#d95f02", "#7570b3", "#b55a5a"]
    for i, ((title, subtitle), color, edge) in enumerate(zip(layers, colors, edge_colors)):
        ax.text(
            i,
            0.62,
            title,
            ha="center",
            va="center",
            fontsize=13 if presentation else 11,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.42", fc=color, ec=edge, lw=1.4),
        )
        ax.text(i, 0.28, subtitle, ha="center", va="center", fontsize=9 if presentation else 8, color="#555555")
        if i < len(layers) - 1:
            ax.annotate("", xy=(i + 0.72, 0.62), xytext=(i + 0.28, 0.62), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.set_xlim(-0.55, len(layers) - 0.45)
    ax.set_ylim(0, 1)
    ax.set_title("How the data is used", loc="left", fontweight="bold", fontsize=14 if presentation else 13)
    add_note(fig, "The project becomes tabular after event aggregation. Player and team rows are snapshots, not permanent identities.")
    return save_latest_figure(fig, output_dir, stem)


def update_readme() -> None:
    backup_before_update(README)
    text = """# Latest Curated Outputs

`outputs/latest/` is the everyday folder for the current approved project assets.

- `figures/`: best current report figures and support visuals.
- `tables/`: key report tables, data lineage tables, and snapshot-label registries.
- `reports/`: short method notes, presentation notes, and report-ready guidance.
- `presentation/`: high-readability slide figures.
- `manifests/`: source-to-destination manifest for curated assets.

Start with:

1. `reports/DATA_USAGE_EXPLANATION.md`
2. `reports/PROJECT_METHOD_RESUME.md`
3. `figures/fig00_data_usage_layers.png`
4. `presentation/slide_data_usage_layers.png`

Use the named-player, team-season, and data-overview visuals here first. Older
experimental branch folders are useful for debugging or appendix detail, but are
not the default place to look when writing the report or presentation.
"""
    README.write_text(text, encoding="utf-8")


def update_selection_doc() -> None:
    backup_before_update(SELECTION_DOC)
    text = """# Latest Output Selection

`outputs/latest/` is now the default place to look for current report and
presentation assets. `outputs/deliverables/` remains the frozen bundle, while
older experimental branches are only needed for appendix detail or debugging.

## Method Explanation Files

- `outputs/latest/reports/DATA_USAGE_EXPLANATION.md`
- `outputs/latest/tables/data_unit_explanation.csv`
- `outputs/latest/tables/data_lineage_table.csv`
- `outputs/latest/reports/PROJECT_METHOD_RESUME.md`
- `outputs/latest/reports/PRESENTATION_SPEAKING_NOTES.md`
- `docs/deliverables/METHOD_WORDING_SNIPPETS.md`

## Best Report Figures

- `fig00_data_usage_layers`: clearest explanation of how raw events become model inputs.
- `fig00_data_coverage_overview`: explains the dataset scale before modelling.
- `fig00_competition_season_coverage`: shows where player snapshots come from.
- `fig00_role_group_distribution`: shows defender/midfielder/attacker/GK coverage.
- `fig00_feature_family_overview`: explains feature families used in the stable setup.
- `fig01_pipeline_overview_v2`: cleaner project workflow.
- `fig02_archetype_feature_heatmap`: main archetype feature interpretation.
- `fig03_archetype_embedding_named_players`: preferred PCA figure with named snapshots.
- `fig04_top_bottom_archetype_differences_v2`: clearer top-vs-bottom composition story.
- `fig05_team_success_model_performance_clean_v2`: model beats baseline.
- `fig06_predicted_vs_actual_team_success_team_season`: team-season prediction plot.
- `fig07_stable_feature_importance`: robust feature importance.
- `fig08_squad_template_balance_v2`: outfield squad-template balance.
- `fig09_formation_fit_scores_v2`: role-slot diagnostic.
- `fig10_goalkeeper_archetypes_v2`: simple GK extension summary.

## Best Presentation Figures

- `slide_data_usage_layers`
- `slide_data_overview`
- `slide_pipeline_overview`
- `slide_named_player_archetype_pca`
- `slide_team_success_story`
- `slide_squad_and_tactics`
- `slide_representative_archetypes_pca` as a backup if archetype labels need more detail.

## Appendix / Support Figures

- Enhanced StatsBomb validation: external validation only.
- Action-value/xT figures: advanced appendix/future-work direction.
- Counterfactual and analogue-supported team-building visuals: appendix/future work.
- Value-data infrastructure outputs: future work unless real value/salary data is added.

## Older Versions To Ignore Unless Debugging

- Older uncleaned `fig03`, `fig06`, `fig08`, `fig09`, and `fig10` variants.
- Experimental branch folders under `outputs/deep_*`, `outputs/action_value_*`,
  `outputs/counterfactual_*`, and `outputs/value_*` unless writing an appendix.
- Pre-curation archives under `outputs/archive/`.

## Labelling Convention

Named player labels refer to player-team-competition snapshots, e.g.
`Lionel Messi (Barcelona, 2017/18)`. Team labels refer to team-season snapshots,
e.g. `Atlético Madrid (La Liga 2017/18)`. Do not describe them as whole-career
or permanent identities.
"""
    SELECTION_DOC.write_text(text, encoding="utf-8")
    latest_copy = LATEST_REPORTS_DIR / "LATEST_OUTPUT_SELECTION.md"
    latest_copy.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_latest_dirs()
    set_clean_style()
    report_paths = draw_layers(LATEST_FIGURES_DIR, "fig00_data_usage_layers", presentation=False)
    slide_paths = draw_layers(LATEST_PRESENTATION_DIR, "slide_data_usage_layers", presentation=True)
    update_readme()
    update_selection_doc()
    append_latest_manifest(
        figure_manifest_rows(
            report_paths,
            Path("scripts/15y_create_data_usage_visual.py"),
            "main_report",
            "Use early in report methods/data section",
            "Layered visual showing how raw events become player/team model inputs.",
            "Explanatory visual only; no model outputs changed.",
        )
        + figure_manifest_rows(
            slide_paths,
            Path("scripts/15y_create_data_usage_visual.py"),
            "presentation",
            "Use near beginning of presentation",
            "Slide version of data-usage layers.",
            "Explanatory visual only.",
        )
        + [
            manifest_row(README, README, "md", "latest_index", "Updated latest folder index.", "Previous copy archived under archive_phase155."),
            manifest_row(SELECTION_DOC, LATEST_REPORTS_DIR / "LATEST_OUTPUT_SELECTION.md", "md", "report_guidance", "Updated latest output selection guide.", "Previous docs copy archived under archive_phase155."),
        ]
    )
    print("Data usage visual and latest indexes updated.")


if __name__ == "__main__":
    main()

