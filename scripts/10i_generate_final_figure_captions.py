import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import OUTPUTS_DIR, update_final_report_manifest  # noqa: E402


FIGURE_CAPTIONS = {
    "final_wyscout_archetype_pca_scatter.png": {
        "caption": "The final Wyscout outfield archetypes are shown in a two-dimensional PCA projection of the clustering feature space. The plot gives visual intuition for broad role structure while also showing that football roles naturally overlap.",
        "notice": "Look for broad role regions rather than perfectly separated islands.",
        "caveat": "PCA compresses many features into two axes, so overlap does not invalidate the archetypes.",
        "section": "Player archetype modelling",
    },
    "final_wyscout_archetype_feature_heatmap.png": {
        "caption": "This heatmap shows which standardized features define each of the 18 frozen outfield archetypes. It is the main interpretability figure for explaining what each manual label means.",
        "notice": "Readable labels should have coherent high/low feature blocks, such as progressors, possession fullbacks, and finishers.",
        "caveat": "The heatmap describes feature profiles, not causal effects on winning.",
        "section": "Player archetype modelling",
    },
    "team_archetype_top_bottom_heatmap.png": {
        "caption": "This figure compares average archetype shares between top, middle, and bottom domestic teams. It motivates why squad composition was modelled as a team-success association problem.",
        "notice": "Top teams show stronger possession/fullback/progressor signals than weaker teams.",
        "caveat": "The sample is 98 domestic team rows, so this is associative rather than causal.",
        "section": "Team composition and success",
    },
    "team_success_feature_importance_stability.png": {
        "caption": "The feature-importance stability plot shows which team-composition variables repeatedly matter across validation folds or resamples. Stable recurring features are more trustworthy than one-off importances.",
        "notice": "Possession progressors, possession fullbacks, defender share, and crossing fullbacks recur as useful signals.",
        "caveat": "Correlated features can exchange importance, so the exact ranking should not be overinterpreted.",
        "section": "Robustness checks",
    },
    "team_success_predicted_vs_actual.png": {
        "caption": "Predicted-versus-actual team success shows how well the composition model tracks points per match under cross-validation. The model improves over a mean baseline but still misses some teams.",
        "notice": "A useful model should follow the diagonal more than a flat cloud.",
        "caveat": "This is not a betting forecast or guaranteed future prediction.",
        "section": "Team composition and success",
    },
    "squad_template_comparison.png": {
        "caption": "The squad-template comparison translates successful-team archetype patterns into plausible target squad mixes. It compares empirical, model-informed, and balanced templates.",
        "notice": "The model-informed template emphasizes possession fullbacks, secure centre backs, and progressors while keeping role balance.",
        "caveat": "This is not an objectively optimal team or a transfer-market plan.",
        "section": "Squad construction",
    },
    "formation_fit_score_comparison.png": {
        "caption": "The formation-fit chart scores how naturally the candidate squad/template fills common tactical role slots. It suggests back-four systems fit best for the available profiles.",
        "notice": "4-3-3 and 4-2-3-1 are the strongest broad fits.",
        "caveat": "Formation fit is a role-balance diagnostic, not a real coach model.",
        "section": "Squad construction and tactical fit",
    },
    "goalkeeper_archetype_feature_heatmap.png": {
        "caption": "This heatmap explains the two goalkeeper archetypes using available distribution/activity features. Goalkeepers are handled separately because their role and feature space differ from outfield players.",
        "notice": "The two labels separate direct distribution and possession distribution profiles.",
        "caveat": "Shot-stopping data is unavailable, so these are incomplete goalkeeper profiles.",
        "section": "Goalkeeper extension",
    },
}


def main() -> None:
    guide_path = PROJECT_ROOT / "docs" / "deep_dive_interpretation" / "PLOT_INTERPRETATION_GUIDE.md"
    manifest_path = OUTPUTS_DIR / "final_report" / "final_report_asset_manifest.csv"
    if not guide_path.exists():
        raise FileNotFoundError(f"Missing plot interpretation guide: {guide_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing final report manifest: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    figures_dir = OUTPUTS_DIR / "final_report" / "figures"
    figure_names = sorted(path.name for path in figures_dir.glob("*.png"))
    rows = []
    for figure in figure_names:
        info = FIGURE_CAPTIONS.get(
            figure,
            {
                "caption": "Final report figure.",
                "notice": "Use this figure only with its surrounding report context.",
                "caveat": "Do not overinterpret a single plot.",
                "section": "Appendix",
            },
        )
        rows.append(
            {
                "figure_filename": figure,
                "short_caption": info["caption"],
                "what_reader_should_notice": info["notice"],
                "caveat": info["caveat"],
                "suggested_report_section": info["section"],
            }
        )
    captions = pd.DataFrame(rows)
    output_csv = OUTPUTS_DIR / "final_report" / "final_figure_captions.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    captions.to_csv(output_csv, index=False)

    doc = "# Final Figure Captions\n\n"
    doc += "These captions are report-ready starting points. They intentionally include caveats so the figures are not overclaimed.\n\n"
    for _, row in captions.iterrows():
        doc += f"## {row['figure_filename']}\n\n"
        doc += f"{row['short_caption']}\n\n"
        doc += f"- What to notice: {row['what_reader_should_notice']}\n"
        doc += f"- Caveat: {row['caveat']}\n"
        doc += f"- Suggested section: {row['suggested_report_section']}\n\n"
    doc_path = PROJECT_ROOT / "docs" / "FINAL_FIGURE_CAPTIONS.md"
    doc_path.write_text(doc, encoding="utf-8")

    update_final_report_manifest(
        [
            {
                "category": "report_polish",
                "asset_type": "table",
                "filename": output_csv.name,
                "required": True,
                "status": "copied",
                "source_path": str(output_csv),
                "destination_path": str(output_csv),
            },
            {
                "category": "report_polish",
                "asset_type": "report",
                "filename": doc_path.name,
                "required": True,
                "status": "copied",
                "source_path": str(doc_path),
                "destination_path": str(doc_path),
            },
        ]
    )
    print(f"Figure captions created: {len(captions)}")


if __name__ == "__main__":
    main()
