# Latest Output Selection

`outputs/latest/` is now the default place to look for current report and
presentation assets. `outputs/deliverables/` remains the frozen bundle, while
older experimental branches are only needed for appendix detail or debugging.

## Method Explanation Files

- `outputs/latest/reports/DATA_USAGE_EXPLANATION.md`
- `outputs/latest/tables/data_unit_explanation.csv`
- `outputs/latest/tables/data_lineage_table.csv`
- `outputs/latest/reports/PROJECT_METHOD_RESUME.md`
- `outputs/latest/reports/PRESENTATION_SPEAKING_NOTES.md`
- `docs/deliverables/METHOD_WORDING_SNIPPETS.md`

## Best Report Figures

- `fig00_data_usage_layers`: clearest explanation of how raw events become model inputs.
- `fig00_data_coverage_overview`: explains the dataset scale before modelling.
- `fig00_competition_season_coverage`: shows where player snapshots come from.
- `fig00_role_group_distribution`: shows defender/midfielder/attacker/GK coverage.
- `fig00_feature_family_overview`: explains feature families used in the stable setup.
- `fig01_pipeline_overview_v2`: cleaner project workflow.
- `fig02_archetype_feature_heatmap`: main archetype feature interpretation.
- `fig03_archetype_embedding_named_players`: preferred PCA figure with named snapshots.
- `fig04_top_bottom_archetype_differences_v2`: clearer top-vs-bottom composition story.
- `fig05_team_success_model_performance_clean_v2`: model beats baseline.
- `fig06_predicted_vs_actual_team_success_team_season`: team-season prediction plot.
- `fig07_stable_feature_importance`: robust feature importance.
- `fig08_squad_template_balance_v2`: outfield squad-template balance.
- `fig09_formation_fit_scores_v2`: role-slot diagnostic.
- `fig10_goalkeeper_archetypes_v2`: simple GK extension summary.

## Best Presentation Figures

- `slide_data_usage_layers`
- `slide_data_overview`
- `slide_pipeline_overview`
- `slide_named_player_archetype_pca`
- `slide_team_success_story`
- `slide_squad_and_tactics`
- `slide_representative_archetypes_pca` as a backup if archetype labels need more detail.

## Appendix / Support Figures

- Enhanced StatsBomb validation: external validation only.
- Action-value/xT figures: advanced appendix/future-work direction.
- Counterfactual and analogue-supported team-building visuals: appendix/future work.
- Value-data infrastructure outputs: future work unless real value/salary data is added.

## Older Versions To Ignore Unless Debugging

- Older uncleaned `fig03`, `fig06`, `fig08`, `fig09`, and `fig10` variants.
- Experimental branch folders under `outputs/deep_*`, `outputs/action_value_*`,
  `outputs/counterfactual_*`, and `outputs/value_*` unless writing an appendix.
- Pre-curation archives under `outputs/archive/`.

## Labelling Convention

Named player labels refer to player-team-competition snapshots, e.g.
`Lionel Messi (Barcelona, 2017/18)`. Team labels refer to team-season snapshots,
e.g. `Atlético Madrid (La Liga 2017/18)`. Do not describe them as whole-career
or permanent identities.
