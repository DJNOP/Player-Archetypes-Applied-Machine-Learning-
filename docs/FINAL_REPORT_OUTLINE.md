# Final Report Outline

## 1. Introduction

- Research question: can football event data produce interpretable player archetypes, and can team archetype composition help explain team success?
- Main data source: Wyscout open event data.
- Main caveat: association, not causal proof.

## 2. Data

- Explain raw event rows: passes, shots, duels, carries, tackles, interceptions, clearances, crosses.
- Explain modelling unit: player-team-season snapshots.
- Recommended figures:
  - `outputs/final_plots/png/slide01_data_usage.png`
  - `outputs/final_plots/png/slide03_dataset_overview.png`
  - `outputs/final_plots/png/slide04_competition_coverage.png`

## 3. Methods

- Event aggregation into tabular player features.
- Frozen 18-archetype Wyscout outfield taxonomy.
- Separate goalkeeper extension.
- Team-season aggregation by archetype shares/minutes.
- Recommended figures:
  - `outputs/final_plots/png/slide02_pipeline.png`
  - `outputs/final_plots/png/slide08_archetype_feature_matrix.png`

## 4. Player Archetypes

- Interpret the 18 frozen outfield archetypes.
- Use named-player snapshots for intuition.
- Recommended figures:
  - `outputs/final_plots/png/slide06_named_player_archetypes.png`
  - `outputs/final_plots/png/slide07_frozen_archetypes_named_snapshots.png`
  - `outputs/final_plots/png/slide09_representative_archetypes.png`

## 5. Team Composition And Success

- Compare archetype composition in stronger and weaker teams.
- Show model performance against baseline.
- Recommended figures:
  - `outputs/final_plots/png/slide13_stable_team_composition_features.png`
  - `outputs/final_plots/png/slide14_model_beats_baseline.png`
  - `outputs/final_plots/png/slide15_predicted_vs_actual_team_success.png`
  - `outputs/final_plots/png/slide16_top_bottom_archetype_differences.png`

## 6. Squad, Formation, And Goalkeepers

- Present squad-template balance as descriptive role mix.
- Present formation fit as a role-slot diagnostic, not a coaching model.
- Present goalkeeper archetypes separately.
- Recommended figures:
  - `outputs/final_plots/png/slide10_goalkeeper_summary.png`
  - `outputs/final_plots/png/slide11_formation_fit.png`
  - `outputs/final_plots/png/slide12_squad_template_balance.png`

## 7. Validation And Appendix

- StatsBomb supports external validation but does not replace Wyscout.
- Action-value/xT is an advanced extension, not the main method.
- Recommended figures:
  - `outputs/final_plots/png/slide18_statsbomb_validation.png`
  - `outputs/final_plots/png/slide19_action_value_model_comparison.png`
  - `outputs/final_plots/png/slide20_xt_grid_action_value.png`

## 8. Limitations And Conclusion

- Small team-season sample.
- Unsupervised labels require human interpretation.
- Player and team rows are snapshots, not permanent identities.
- No betting or odds data.
- No causal guarantee.
