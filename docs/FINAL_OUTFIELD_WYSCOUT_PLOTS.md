# Final Outfield Wyscout Plots

Use `outputs/final_wyscout_outfield/` as the final main plot folder.

## Main Figures

1. `fig01_data_pipeline`
2. `fig_raw_event_data_example`
3. `fig02_wyscout_data_overview`
4. `fig03_competition_coverage`
5. `fig04_role_group_distribution`
6. `fig05_named_player_archetype_map`
7. `fig06_archetype_centres_map`
8. `fig07_archetype_feature_matrix`
9. `fig07b_archetype_feature_matrix_simplified`
10. `fig08_model_performance`
11. `fig09_predicted_vs_actual_team_success`
12. `fig10_top_bottom_archetype_differences`
13. `fig11_team_composition_feature_importance`
14. `fig12_squad_template_balance`

Optional support: `fig13_formation_role_slot_fit`.

Recommended validation support:

- `fig14_null_model_validation`
- `fig15_residual_diagnostics`

Auxiliary only:

- `fig16_top_quartile_roc_curve`, if included, because ROC requires converting the regression target to top-quarter classification.

Do not use goalkeeper, xT/action-value, StatsBomb, Superliga, source-classifier, or combined-data figures in the main story.
