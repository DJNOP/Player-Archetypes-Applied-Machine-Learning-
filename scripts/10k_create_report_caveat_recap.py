import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import OUTPUTS_DIR, update_final_report_manifest  # noqa: E402


CAVEATS = [
    {
        "caveat": "Association, not causal proof",
        "where_to_use": "Abstract, methods, team-success results, conclusion",
        "wording": "The models describe associations between squad composition and team success; they are not causal proof and do not prove that changing a profile causes better results.",
    },
    {
        "caveat": "No betting or odds data used",
        "where_to_use": "Data section and limitations",
        "wording": "No betting, bookmaker, or odds data were used anywhere in the project.",
    },
    {
        "caveat": "Small team sample",
        "where_to_use": "Team-success modelling and robustness",
        "wording": "The domestic team-success analysis uses 98 domestic rows, so results should be interpreted cautiously.",
    },
    {
        "caveat": "Human-interpreted unsupervised labels",
        "where_to_use": "Archetype modelling",
        "wording": "Archetype labels are human interpretations of unsupervised clusters, not ground-truth football categories.",
    },
    {
        "caveat": "Action-value per90 reliability",
        "where_to_use": "Action-value appendix",
        "wording": "Action-value per90 rankings require minutes/action reliability filters because low-minute players can produce unstable rates.",
    },
    {
        "caveat": "FBref recent-player feature overlap",
        "where_to_use": "Current/recent player matching",
        "wording": "FBref-derived recent-player matching is approximate because only a limited set of features overlaps with the Wyscout archetype space.",
    },
    {
        "caveat": "Goalkeeper data limitations",
        "where_to_use": "Goalkeeper extension",
        "wording": "Goalkeeper archetypes are distribution-focused because public shot-stopping features are unavailable in the project data.",
    },
    {
        "caveat": "Tactical fit is not a coach model",
        "where_to_use": "Formation fit",
        "wording": "Formation fit is a role-balance diagnostic, not a model of real coach tactics or match plans.",
    },
    {
        "caveat": "Counterfactuals are simulations",
        "where_to_use": "Counterfactual appendix/future work",
        "wording": "Counterfactual recommendations are model simulations and illustrative profile matches, not transfer guarantees.",
    },
]


CHECKLIST = """# Report Writing Checklist

## Required Main Figures

- `final_wyscout_archetype_pca_scatter.png`
- `final_wyscout_archetype_feature_heatmap.png`
- `team_archetype_top_bottom_heatmap.png`
- `team_success_feature_importance_stability.png`
- `team_success_predicted_vs_actual.png`
- `squad_template_comparison.png`
- `formation_fit_score_comparison.png`
- `goalkeeper_archetype_feature_heatmap.png`

## Required Main Tables

- `final_wyscout_archetype_summary.csv`
- `final_manual_archetype_label_mapping.csv`
- `team_success_robustness_model_results.csv`
- `team_success_feature_importance_stability.csv`
- `squad_template_model_informed.csv`
- `formation_fit_scores_available_data.csv`
- `goalkeeper_archetype_summary.csv`
- `main_results_vs_appendix.csv`
- `final_report_caveat_recap.csv`

## Optional Appendix Figures/Tables

- Deep-dive granularity and stability assets
- Rich v2 feature-learning summaries
- Action-value/xT validation and player cards
- Counterfactual team-building and analogue-support tables

## Must-Include Caveats

- Association, not causal proof.
- No betting or odds data were used.
- The team sample is small: 98 domestic rows.
- Archetype labels are human interpretations of unsupervised clusters.
- FBref/current-player matching is approximate because feature overlap is limited.
- Action-value per90 rankings need reliability filters.
- Tactical fit is not a coach model.
- Counterfactual recommendations are not transfer guarantees.

## Recommended Section Order

1. Introduction and research question
2. Data sources and preprocessing
3. Feature engineering
4. Player archetype modelling
5. Team composition and success modelling
6. Robustness checks
7. Squad templates, goalkeeper extension, and tactical fit
8. Appendix experiments and future work
9. Limitations
10. Conclusion

## What Not To Overclaim

- Do not say the archetypes are ground truth.
- Do not say the team-success model is causal.
- Do not say the squad template is the best possible football team.
- Do not present recent FBref candidates as a true current dream team.
- Do not present counterfactual recommendations as guaranteed transfer effects.
"""


def main() -> None:
    caveats = pd.DataFrame(CAVEATS)
    output_csv = OUTPUTS_DIR / "final_report" / "tables" / "final_report_caveat_recap.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    caveats.to_csv(output_csv, index=False)

    doc = "# Final Report Caveat Recap\n\n"
    doc += "These are the caveats that should be repeated in the relevant report sections.\n\n"
    doc += caveats.to_markdown(index=False)
    doc += "\n"
    caveat_doc = PROJECT_ROOT / "docs" / "FINAL_REPORT_CAVEAT_RECAP.md"
    caveat_doc.write_text(doc, encoding="utf-8")

    checklist_doc = PROJECT_ROOT / "docs" / "REPORT_WRITING_CHECKLIST.md"
    checklist_doc.write_text(CHECKLIST, encoding="utf-8")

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
                "filename": caveat_doc.name,
                "required": True,
                "status": "copied",
                "source_path": str(caveat_doc),
                "destination_path": str(caveat_doc),
            },
            {
                "category": "report_polish",
                "asset_type": "report",
                "filename": checklist_doc.name,
                "required": True,
                "status": "copied",
                "source_path": str(checklist_doc),
                "destination_path": str(checklist_doc),
            },
        ]
    )
    print(f"Caveat recap rows created: {len(caveats)}")
    print(f"Checklist created: {checklist_doc}")


if __name__ == "__main__":
    main()
