# Source Module Cleanup Report

Moved 30 optional source modules to `local_archive/src/`. Core and visible-script dependencies remain in `src/`.

| module | path | classification | imported_by_visible_code | moved | archive_path | reason |
| --- | --- | --- | --- | --- | --- | --- |
| __init__ | src/__init__.py | core | True | False |  | package marker |
| action_value_learning | src/action_value_learning.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/action_value_learning.py | not imported by visible scripts/core tests |
| action_value_validation | src/action_value_validation.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/action_value_validation.py | not imported by visible scripts/core tests |
| action_value_xt | src/action_value_xt.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/action_value_xt.py | not imported by visible scripts/core tests |
| archetype_review | src/archetype_review.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| clustering | src/clustering.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| clustering_experiments | src/clustering_experiments.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| config | src/config.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| counterfactual_analogues | src/counterfactual_analogues.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/counterfactual_analogues.py | not imported by visible scripts/core tests |
| counterfactual_team_building | src/counterfactual_team_building.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/counterfactual_team_building.py | not imported by visible scripts/core tests |
| current_player_matching | src/current_player_matching.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| data_expansion_role_validation | src/data_expansion_role_validation.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/data_expansion_role_validation.py | not imported by visible scripts/core tests |
| data_loading | src/data_loading.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| deep_dive | src/deep_dive.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/deep_dive.py | not imported by visible scripts/core tests |
| deep_dive_interpretation | src/deep_dive_interpretation.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/deep_dive_interpretation.py | not imported by visible scripts/core tests |
| deep_feature_learning | src/deep_feature_learning.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/deep_feature_learning.py | not imported by visible scripts/core tests |
| deep_feature_learning_v2 | src/deep_feature_learning_v2.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/deep_feature_learning_v2.py | not imported by visible scripts/core tests |
| deep_feature_learning_v3 | src/deep_feature_learning_v3.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/deep_feature_learning_v3.py | not imported by visible scripts/core tests |
| deliverables_cleanup | src/deliverables_cleanup.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| fbref_clustering | src/fbref_clustering.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| fbref_current_players | src/fbref_current_players.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| fbref_diagnostics | src/fbref_diagnostics.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| fbref_features | src/fbref_features.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| fbref_loader | src/fbref_loader.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| features | src/features.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| final_archetypes | src/final_archetypes.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| final_plot_cleanup | src/final_plot_cleanup.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| full_pipeline_audit | src/full_pipeline_audit.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| goalkeeper_archetypes | src/goalkeeper_archetypes.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| goalkeeper_features | src/goalkeeper_features.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| labeling_helpers | src/labeling_helpers.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| latest_outputs | src/latest_outputs.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| manual_archetype_labels | src/manual_archetype_labels.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| metadata_sources | src/metadata_sources.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| more_data_visuals | src/more_data_visuals.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/more_data_visuals.py | not imported by visible scripts/core tests |
| output_cleaner | src/output_cleaner.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| passing_network_features | src/passing_network_features.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/passing_network_features.py | not imported by visible scripts/core tests |
| player_entity_matching | src/player_entity_matching.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/player_entity_matching.py | not imported by visible scripts/core tests |
| player_evolution | src/player_evolution.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/player_evolution.py | not imported by visible scripts/core tests |
| player_matching | src/player_matching.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| plot_style | src/plot_style.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| possession_features | src/possession_features.py | core_or_visible_dependency | False | False |  | kept for visible workflow |
| possession_features_v2 | src/possession_features_v2.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/possession_features_v2.py | not imported by visible scripts/core tests |
| pre_github_cleanup | src/pre_github_cleanup.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| report_style | src/report_style.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| rich_feature_selection | src/rich_feature_selection.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/rich_feature_selection.py | not imported by visible scripts/core tests |
| role_taxonomy_comparison | src/role_taxonomy_comparison.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/role_taxonomy_comparison.py | not imported by visible scripts/core tests |
| squad_templates | src/squad_templates.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| statsbomb_360_audit | src/statsbomb_360_audit.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/statsbomb_360_audit.py | not imported by visible scripts/core tests |
| statsbomb_external_features | src/statsbomb_external_features.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/statsbomb_external_features.py | not imported by visible scripts/core tests |
| statsbomb_open_expansion | src/statsbomb_open_expansion.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/statsbomb_open_expansion.py | not imported by visible scripts/core tests |
| statsbomb_overlap_features | src/statsbomb_overlap_features.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/statsbomb_overlap_features.py | not imported by visible scripts/core tests |
| statsbomb_possession_features | src/statsbomb_possession_features.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/statsbomb_possession_features.py | not imported by visible scripts/core tests |
| statsbomb_zone_features | src/statsbomb_zone_features.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/statsbomb_zone_features.py | not imported by visible scripts/core tests |
| tactical_fit | src/tactical_fit.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| team_composition | src/team_composition.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| team_success | src/team_success.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| team_success_models | src/team_success_models.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| team_success_robustness | src/team_success_robustness.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| validation | src/validation.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| value_data | src/value_data.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| value_data_acquisition | src/value_data_acquisition.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/value_data_acquisition.py | not imported by visible scripts/core tests |
| value_data_ingestion | src/value_data_ingestion.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/value_data_ingestion.py | not imported by visible scripts/core tests |
| value_data_real_dataset_run | src/value_data_real_dataset_run.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/value_data_real_dataset_run.py | not imported by visible scripts/core tests |
| value_data_real_ingestion | src/value_data_real_ingestion.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/value_data_real_ingestion.py | not imported by visible scripts/core tests |
| value_player_matching | src/value_player_matching.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/value_player_matching.py | not imported by visible scripts/core tests |
| wyscout_event_utils | src/wyscout_event_utils.py | core_or_visible_dependency | False | False |  | kept for visible workflow |
| wyscout_features | src/wyscout_features.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| wyscout_loader | src/wyscout_loader.py | core_or_visible_dependency | True | False |  | kept for visible workflow |
| zone_features | src/zone_features.py | optional_or_experimental | False | True | local_archive/src/20260520_111926/zone_features.py | not imported by visible scripts/core tests |