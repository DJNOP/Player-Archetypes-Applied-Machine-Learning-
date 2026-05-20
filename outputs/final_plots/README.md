# Final Plot Package

`outputs/final_plots/` is the single export folder for final report and presentation figures.

- `png/`: every final figure as PNG.
- `pdf/`: report-friendly PDF versions.
- `svg/`: editable vector versions.
- `presentation/`: slide-ready PNG copies.
- `manifest.csv`: title, source script, intended use, and short description.
- `label_placement_report.csv`: label-overlap checks for scatter plots.
- `archetype_matrix_role_metadata.csv`: role-strip metadata for the archetype matrix.

The local-only `archive/` folder is ignored by Git and should not be committed.

## Figures

- `slide01_data_usage.png`: how the data becomes model input.
- `slide02_pipeline.png`: stable project pipeline.
- `slide03_dataset_overview.png`: dataset scale.
- `slide04_competition_coverage.png`: competition coverage.
- `slide05_role_group_distribution.png`: role-group coverage.
- `slide06_named_player_archetypes.png`: named-player archetype map.
- `slide07_frozen_archetypes_named_snapshots.png`: frozen archetypes with player snapshots.
- `slide08_archetype_feature_matrix.png`: archetype feature matrix.
- `slide09_representative_archetypes.png`: one representative per archetype.
- `slide10_goalkeeper_summary.png`: goalkeeper archetypes.
- `slide11_formation_fit.png`: formation role-slot fit.
- `slide12_squad_template_balance.png`: squad-template role balance.
- `slide13_stable_team_composition_features.png`: stable team-composition features.
- `slide14_model_beats_baseline.png`: team-success model beats baseline.
- `slide15_predicted_vs_actual_team_success.png`: predicted vs actual team success.
- `slide16_top_bottom_archetype_differences.png`: stronger vs weaker team profiles.
- `slide17_feature_families.png`: stable feature families.
- `slide18_statsbomb_validation.png`: StatsBomb validation.
- `slide19_action_value_model_comparison.png`: action-value extension.
- `slide20_xt_grid_action_value.png`: Expected Threat grid.
