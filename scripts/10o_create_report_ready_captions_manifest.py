import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.report_style import (  # noqa: E402
    REPORT_READY_CAPTIONS_DIR,
    REPORT_READY_DOCS_DIR,
    REPORT_READY_FIGURES_DIR,
    REPORT_READY_LATEX_DIR,
    REPORT_READY_MANIFEST_DIR,
    REPORT_READY_TABLES_DIR,
    prepare_report_ready_dirs,
)


FIGURE_CAPTIONS = {
    "fig01_pipeline_overview": ("Project pipeline from Wyscout events to player archetypes, team composition, success modelling, and squad templates.", "Notice that appendix experiments are not required for the stable main result.", "Methods"),
    "fig02_archetype_feature_heatmap": ("Standardized feature profiles for the 18 frozen Wyscout outfield archetypes.", "Use this as the main interpretability figure for the manual labels.", "Player archetypes"),
    "fig03_archetype_embedding_overview": ("Two-dimensional PCA overview of the final archetype space.", "Broad role structure is visible, but football profiles overlap.", "Player archetypes"),
    "fig04_top_bottom_archetype_differences": ("Largest archetype-composition differences between top- and bottom-quartile teams.", "Positive bars are more common in successful teams; this is not causal proof.", "Team composition and success"),
    "fig05_model_performance_vs_baseline": ("Cross-validated team-success model performance compared with a mean baseline.", "Composition models reduce error and improve R2 relative to baseline.", "Team composition and success"),
    "fig06_predicted_vs_actual_team_success": ("Predicted versus actual points per match under cross-validation.", "The model is useful but still has visible residual errors.", "Team composition and success"),
    "fig07_stable_feature_importance": ("Most stable team-composition importance signals across robustness checks.", "Recurring features are more trustworthy than one-off importances.", "Robustness"),
    "fig08_squad_template_comparison": ("Role-balance comparison between balanced and model-informed squad templates.", "The model-informed template still keeps a plausible role balance.", "Squad template and tactics"),
    "fig09_formation_fit_scores": ("Role-slot fit scores for common formations.", "4-3-3 and 4-2-3-1 fit best, but this is not a coach model.", "Squad template and tactics"),
    "fig10_goalkeeper_archetypes": ("Summary of the two goalkeeper archetypes.", "The labels are distribution-focused because shot-stopping data is unavailable.", "Goalkeepers"),
    "appendix_figA1_archetype_granularity_tradeoff": ("Granularity tradeoff for 18, 30, 45, and 60 archetypes.", "18 is most stable/reportable; 30 is future-work; 45/60 fragment.", "Appendix"),
    "appendix_figA2_action_value_xt_heatmap": ("Expected Threat grid used in the action-value appendix.", "The 12x8 grid was stable and spatially sensible.", "Appendix"),
    "appendix_figA3_action_value_model_comparison": ("Action-value team-success comparison across setups.", "Soft action-value profiles improve association but remain appendix-only.", "Appendix"),
    "appendix_figA4_counterfactual_confidence": ("Counterfactual recommendation confidence after analogue-support checks.", "Only a subset of recommendations remains high confidence.", "Appendix"),
}


TABLE_CAPTIONS = {
    "table01_data_sources": "Data sources and their role in the project.",
    "table02_final_archetypes": "Final 18 frozen Wyscout outfield archetypes.",
    "table03_goalkeeper_archetypes": "Goalkeeper archetypes and limitations.",
    "table04_model_results": "Leave-One-Competition-Out team-success model results.",
    "table05_robustness_summary": "Robustness/null-test summary for team-success modelling.",
    "table06_feature_importance": "Most stable team-composition features.",
    "table07_squad_template": "Model-informed squad-template archetypes.",
    "table08_main_vs_appendix": "Main results versus appendix/future-work experiments.",
    "appendix_tableA1_action_value_method_comparison": "Action-value appendix model comparison.",
    "appendix_tableA2_granularity_future_work": "Archetype granularity future-work summary.",
    "appendix_tableA3_counterfactual_high_confidence": "High-confidence counterfactual examples.",
}


def create_manifest() -> pd.DataFrame:
    rows = []
    for path in sorted(REPORT_READY_FIGURES_DIR.glob("*")):
        if path.suffix.lower() in {".png", ".pdf"}:
            stem = path.stem
            rows.append(
                {
                    "asset_type": "figure",
                    "asset_id": stem,
                    "file": path.relative_to(PROJECT_ROOT).as_posix(),
                    "format": path.suffix.lower().replace(".", ""),
                    "caption_available": stem in FIGURE_CAPTIONS,
                    "section": FIGURE_CAPTIONS.get(stem, ("", "", "Appendix"))[2],
                }
            )
    for path in sorted(REPORT_READY_TABLES_DIR.glob("*")):
        if path.suffix.lower() in {".csv", ".md"}:
            stem = path.stem
            rows.append(
                {
                    "asset_type": "table",
                    "asset_id": stem,
                    "file": path.relative_to(PROJECT_ROOT).as_posix(),
                    "format": path.suffix.lower().replace(".", ""),
                    "caption_available": stem in TABLE_CAPTIONS,
                    "section": "Appendix" if stem.startswith("appendix_") else "Main report",
                }
            )
    for path in sorted(REPORT_READY_LATEX_DIR.glob("*.tex")):
        stem = path.stem
        rows.append(
            {
                "asset_type": "latex_table",
                "asset_id": stem,
                "file": path.relative_to(PROJECT_ROOT).as_posix(),
                "format": "tex",
                "caption_available": stem in TABLE_CAPTIONS,
                "section": "Appendix" if stem.startswith("appendix_") else "Main report",
            }
        )
    return pd.DataFrame(rows)


def write_structure_doc() -> None:
    text = """# Report Structure With Assets

## 1. Introduction

- Use the research question and final caveat recap.

## 2. Data

- Table 1: `table01_data_sources`

## 3. Methods

- Figure 1: `fig01_pipeline_overview`
- Table 2: `table02_final_archetypes`

## 4. Player Archetypes

- Figure 2: `fig02_archetype_feature_heatmap`
- Figure 3: `fig03_archetype_embedding_overview`
- Table 2: `table02_final_archetypes`

## 5. Team Composition And Success

- Figure 4: `fig04_top_bottom_archetype_differences`
- Figure 5: `fig05_model_performance_vs_baseline`
- Figure 6: `fig06_predicted_vs_actual_team_success`
- Table 4: `table04_model_results`

## 6. Robustness

- Table 5: `table05_robustness_summary`
- Figure 7: `fig07_stable_feature_importance`

## 7. Squad Template And Tactics

- Figure 8: `fig08_squad_template_comparison`
- Figure 9: `fig09_formation_fit_scores`
- Table 7: `table07_squad_template`

## 8. Goalkeepers

- Figure 10: `fig10_goalkeeper_archetypes`
- Table 3: `table03_goalkeeper_archetypes`

## 9. Appendix/Future Work

- Appendix Figure A1: archetype granularity
- Appendix Figure A2: action-value xT heatmap
- Appendix Figure A3: action-value model comparison
- Appendix Figure A4: counterfactual confidence
- Appendix tables A1-A3

## 10. Limitations And Conclusion

- Use `final_report_caveat_recap.csv` and `REPORT_WRITING_CHECKLIST.md`.
"""
    (REPORT_READY_DOCS_DIR / "REPORT_STRUCTURE_WITH_ASSETS.md").write_text(text, encoding="utf-8")


def main() -> None:
    prepare_report_ready_dirs(archive_existing=False)
    figure_rows = []
    for stem, (caption, notice, section) in FIGURE_CAPTIONS.items():
        if (REPORT_READY_FIGURES_DIR / f"{stem}.png").exists():
            figure_rows.append(
                {
                    "asset_id": stem,
                    "caption": caption,
                    "what_to_notice": notice,
                    "caveat": "Interpret as association/diagnostic unless explicitly stated otherwise.",
                    "suggested_report_section": section,
                }
            )
    figure_captions = pd.DataFrame(figure_rows)
    figure_captions.to_csv(REPORT_READY_CAPTIONS_DIR / "figure_captions.csv", index=False)

    table_rows = []
    for stem, caption in TABLE_CAPTIONS.items():
        if (REPORT_READY_TABLES_DIR / f"{stem}.csv").exists():
            table_rows.append(
                {
                    "asset_id": stem,
                    "caption": caption,
                    "what_to_notice": "Use this table to support the report narrative without overclaiming.",
                    "caveat": "See the caveat recap for limitations.",
                    "suggested_report_section": "Appendix" if stem.startswith("appendix_") else "Main report",
                }
            )
    table_captions = pd.DataFrame(table_rows)
    table_captions.to_csv(REPORT_READY_CAPTIONS_DIR / "table_captions.csv", index=False)

    manifest = create_manifest()
    manifest.to_csv(REPORT_READY_MANIFEST_DIR / "report_ready_asset_manifest.csv", index=False)
    write_structure_doc()

    guide = "# Report-Ready Asset Guide\n\n"
    guide += "This folder contains polished copies of the final report figures and compact report tables. It does not replace the stable model outputs.\n\n"
    guide += "## Figures\n\n"
    guide += figure_captions[["asset_id", "caption", "suggested_report_section"]].to_markdown(index=False)
    guide += "\n\n## Tables\n\n"
    guide += table_captions[["asset_id", "caption", "suggested_report_section"]].to_markdown(index=False)
    guide += "\n"
    (REPORT_READY_DOCS_DIR / "REPORT_READY_ASSET_GUIDE.md").write_text(guide, encoding="utf-8")
    print(f"Captions created: {len(figure_captions)} figures, {len(table_captions)} tables.")
    print(f"Manifest rows: {len(manifest)}")


if __name__ == "__main__":
    main()
