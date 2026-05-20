# Final Report Outline

## 1. Introduction

- Present the research question: whether event-derived player archetypes can explain successful squad composition.
- State the framing: association and interpretability, not causal proof.
- Reference: `docs/FINAL_PROJECT_SUMMARY.md`.

## 2. Data

- Describe StatsBomb prototype, Wyscout main dataset, FBref validation/recent-player role.
- Explain why Wyscout is the main source.
- Mention Wyscout competitions: England, France, Germany, Italy, Spain, World_Cup, European_Championship.
- Reference tables:
  - `outputs/final_report/tables/final_wyscout_archetype_summary.csv`
  - `outputs/final_report/tables/goalkeeper_archetype_summary.csv`

## 3. Feature Engineering

- Explain player-team-competition rows, per-90 features, role filters, metadata handling.
- Note that physical variables are descriptive only.
- Note that country/nationality and betting/odds data are excluded.
- Reference: `docs/CLAIMS_AND_LIMITATIONS.md`.

## 4. Player Archetype Modelling

- Describe frozen 18 outfield Wyscout archetypes.
- Explain manual label freeze and human interpretation.
- Explain separate goalkeeper clustering and its limits.
- Reference figures:
  - `outputs/final_report/figures/final_wyscout_archetype_pca_scatter.png`
  - `outputs/final_report/figures/final_wyscout_archetype_feature_heatmap.png`
  - `outputs/final_report/figures/goalkeeper_archetype_feature_heatmap.png`
- Reference tables:
  - `outputs/final_report/tables/final_manual_archetype_label_mapping.csv`
  - `outputs/final_report/tables/final_wyscout_archetype_summary.csv`
  - `outputs/final_report/tables/goalkeeper_archetype_summary.csv`

## 5. Team Composition And Success

- Explain team archetype share features.
- State domestic modelling sample: 98 team-competition rows.
- Summarize main target: points per match.
- Reference figures:
  - `outputs/final_report/figures/team_archetype_top_bottom_heatmap.png`
  - `outputs/final_report/figures/team_success_predicted_vs_actual.png`
- Reference tables:
  - `outputs/final_report/tables/top_bottom_archetype_comparison.csv`
  - `outputs/final_report/tables/team_success_robustness_model_results.csv`

## 6. Robustness Checks

- Present Leave-One-Competition-Out, KFold, repeated KFold, bootstrap, and shuffled-target null tests.
- Highlight full Random Forest and reduced grouped-feature Gradient Boosting results.
- Explain feature importance stability.
- Add a methodological sensitivity analysis subsection:
  - data source comparison
  - feature ablation
  - clustering method comparison
  - archetype granularity search
  - team-success sensitivity to archetype count
- Use this subsection to justify keeping 18 Wyscout archetypes in the final report.
- Reference figure:
  - `outputs/final_report/figures/team_success_feature_importance_stability.png`
  - `outputs/final_report/appendix/figures/archetype_granularity_tradeoff.png`
  - `outputs/final_report/appendix/figures/cluster_stability_comparison.png`
- Reference table:
  - `outputs/final_report/tables/team_success_feature_importance_stability.csv`
  - `outputs/final_report/appendix/tables/data_source_comparison.csv`
  - `outputs/final_report/appendix/tables/feature_ablation_results.csv`
  - `outputs/final_report/appendix/tables/clustering_method_comparison.csv`
  - `outputs/final_report/appendix/tables/archetype_granularity_results.csv`
  - `outputs/final_report/appendix/tables/team_success_archetype_granularity_sensitivity.csv`

## 7. Squad Construction And Tactical Fit

- Describe top-quartile, model-informed, and balanced templates.
- Explain available-data historical squad and FBref recent-player candidate squad.
- Explain goalkeeper slots and formation role-fit scoring.
- Reference figures:
  - `outputs/final_report/figures/squad_template_comparison.png`
  - `outputs/final_report/figures/formation_fit_score_comparison.png`
- Reference tables:
  - `outputs/final_report/tables/squad_template_model_informed.csv`
  - `outputs/final_report/tables/available_data_candidate_starting_xi_with_gk.csv`
  - `outputs/final_report/tables/recent_candidate_starting_xi_with_gk.csv`
  - `outputs/final_report/tables/formation_fit_scores_available_data.csv`

## 8. Discussion

- Interpret the football meaning of possession fullbacks, secure centre backs, possession progressors, and role balance.
- Discuss why more rows alone did not make FBref the main archetype source.
- Discuss tactical fit as a report-friendly diagnostic rather than an optimization engine.

## 9. Limitations

- Limited domestic team sample.
- Association, not causal proof.
- Human-interpreted unsupervised labels.
- Recent-player matching has limited feature overlap.
- GK archetypes lack shot-stopping.
- Coach profile is a placeholder only.
- Reference: `docs/CLAIMS_AND_LIMITATIONS.md`.

## 10. Conclusion

- Summarize the deliverable: frozen archetypes, validated team-composition signal, exploratory squad templates, goalkeeper extension, and final report assets.
- State next step: write final report and presentation, not add new modelling.
