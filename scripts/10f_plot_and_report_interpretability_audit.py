import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import (  # noqa: E402
    AUDIT_TABLES_DIR,
    OUTPUTS_DIR,
    prepare_full_pipeline_audit_dirs,
    read_csv_if_exists,
    relative,
    write_audit_doc,
)


EXPECTED_FIGURES = [
    "final_wyscout_archetype_pca_scatter.png",
    "final_wyscout_archetype_feature_heatmap.png",
    "team_archetype_top_bottom_heatmap.png",
    "team_success_feature_importance_stability.png",
    "team_success_predicted_vs_actual.png",
    "squad_template_comparison.png",
    "formation_fit_score_comparison.png",
    "goalkeeper_archetype_feature_heatmap.png",
]
EXPECTED_TABLES = [
    "final_wyscout_archetype_summary.csv",
    "final_manual_archetype_label_mapping.csv",
    "team_success_robustness_model_results.csv",
    "team_success_feature_importance_stability.csv",
    "top_bottom_archetype_comparison.csv",
    "squad_template_model_informed.csv",
    "available_data_candidate_starting_xi_with_gk.csv",
    "formation_fit_scores_available_data.csv",
    "goalkeeper_archetype_summary.csv",
]


def main() -> None:
    prepare_full_pipeline_audit_dirs()
    final_root = OUTPUTS_DIR / "final_report"
    plot_summary = read_csv_if_exists(OUTPUTS_DIR / "deep_dive_interpretation" / "tables" / "plot_interpretation_summary.csv")
    guide_plots = set(plot_summary["plot_name"]) if not plot_summary.empty and "plot_name" in plot_summary.columns else set()
    figure_rows = []
    for figure in EXPECTED_FIGURES:
        path = final_root / "figures" / figure
        figure_rows.append(
            {
                "figure": figure,
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else 0,
                "filename_meaningful": len(figure.replace(".png", "").split("_")) >= 3,
                "has_interpretation_note": figure in guide_plots,
                "use_in_report": True,
            }
        )
    figure_audit = pd.DataFrame(figure_rows)
    figure_audit.to_csv(AUDIT_TABLES_DIR / "final_plot_interpretability_audit.csv", index=False)

    manifest = read_csv_if_exists(final_root / "final_report_asset_manifest.csv")
    asset_rows = []
    for table in EXPECTED_TABLES:
        path = final_root / "tables" / table
        asset_rows.append(
            {
                "asset": table,
                "asset_type": "table",
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else 0,
                "clear_role": True,
                "in_manifest": (not manifest.empty and table in set(manifest.get("filename", pd.Series(dtype=str)))),
            }
        )
    for figure in EXPECTED_FIGURES:
        path = final_root / "figures" / figure
        asset_rows.append(
            {
                "asset": figure,
                "asset_type": "figure",
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else 0,
                "clear_role": True,
                "in_manifest": (not manifest.empty and figure in set(manifest.get("filename", pd.Series(dtype=str)))),
            }
        )
    # Flag unexpected root-level final-report figures only; appendix assets are allowed.
    expected_set = set(EXPECTED_FIGURES)
    for path in sorted((final_root / "figures").glob("*.png")) if (final_root / "figures").exists() else []:
        if path.name not in expected_set:
            asset_rows.append(
                {
                    "asset": path.name,
                    "asset_type": "unexpected_figure",
                    "exists": True,
                    "size_bytes": path.stat().st_size,
                    "clear_role": False,
                    "in_manifest": (not manifest.empty and path.name in set(manifest.get("filename", pd.Series(dtype=str)))),
                }
            )
    asset_audit = pd.DataFrame(asset_rows)
    asset_audit.to_csv(AUDIT_TABLES_DIR / "final_report_asset_quality_audit.csv", index=False)

    doc = "# Plot And Report Interpretability Audit\n\n"
    doc += "Final report figures and high-value tables were checked for existence, manifest coverage, meaningful filenames, and plot-guide coverage.\n\n"
    doc += "## Figure Audit\n\n"
    doc += figure_audit.to_markdown(index=False)
    doc += "\n\n## Asset Audit\n\n"
    doc += asset_audit.head(40).to_markdown(index=False)
    write_audit_doc("PLOT_AND_REPORT_INTERPRETABILITY_AUDIT.md", doc)
    print(f"Figures audited: {len(figure_audit)}; assets audited: {len(asset_audit)}")


if __name__ == "__main__":
    main()
