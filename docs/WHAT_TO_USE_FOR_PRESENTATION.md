# What To Use For Presentation

Use `outputs/final_wyscout_outfield/presentation_clean/`.

Recommended main sequence:

1. `fig01_data_pipeline`
2. `fig_raw_event_data_example`
3. `fig02_wyscout_data_overview`
4. `fig05_named_player_archetype_map`
5. `fig07b_archetype_feature_matrix_simplified`
6. `fig08_model_performance`
7. `fig09_predicted_vs_actual_team_success`
8. `fig14_null_model_validation`
9. `fig10_top_bottom_archetype_differences`
10. `fig11_team_composition_feature_importance`

Optional support:

- `fig06_archetype_centres_map`
- `fig12_squad_template_balance`
- `fig13_formation_role_slot_fit`
- `fig15_residual_diagnostics`
- `fig16_top_quartile_roc_curve`

`fig16_top_quartile_roc_curve` is auxiliary only: the main task is regression, and ROC is valid only after converting points per match into top-quarter versus non-top-quarter team seasons.

Avoid goalkeeper, xT/action-value, StatsBomb, Superliga, domain-shift, source-classifier, and combined-data plots in the main talk.
