# What To Use For The Report

Use `outputs/final_plots/` as the figure source.

## Figure Folders

- PNG: `outputs/final_plots/png/`
- PDF: `outputs/final_plots/pdf/`
- Manifest: `outputs/final_plots/manifest.csv`

## Clean Figure Set

Use these 20 final plot names. PNG and PDF versions share the same stems.

1. `slide01_data_usage`
2. `slide02_pipeline`
3. `slide03_dataset_overview`
4. `slide04_competition_coverage`
5. `slide05_role_group_distribution`
6. `slide06_named_player_archetypes`
7. `slide07_frozen_archetypes_named_snapshots`
8. `slide08_archetype_feature_matrix`
9. `slide09_representative_archetypes`
10. `slide10_goalkeeper_summary`
11. `slide11_formation_fit`
12. `slide12_squad_template_balance`
13. `slide13_stable_team_composition_features`
14. `slide14_model_beats_baseline`
15. `slide15_predicted_vs_actual_team_success`
16. `slide16_top_bottom_archetype_differences`
17. `slide17_feature_families`
18. `slide18_statsbomb_validation`
19. `slide19_action_value_model_comparison`
20. `slide20_xt_grid_action_value`

## Suggested Report Sections

- Data and pipeline: slides 01-05
- Player archetypes: slides 06-09
- Goalkeepers, squad, and tactics: slides 10-12
- Team-success modelling: slides 13-17
- Appendix validation/future work: slides 18-20

## Key Tables And Metadata

- `outputs/latest/manifests/stable_metrics_snapshot.csv`
- `outputs/latest/manifests/latest_curated_manifest.csv`
- `outputs/deliverables/manifests/deliverables_manifest.csv`
- `outputs/final_plots/archetype_matrix_role_metadata.csv`
- `outputs/final_plots/label_placement_report.csv`

## Caveat

The report should describe team-success results as associations, not causal proof. Player labels refer to player-team-season snapshots, not whole-career identities.
