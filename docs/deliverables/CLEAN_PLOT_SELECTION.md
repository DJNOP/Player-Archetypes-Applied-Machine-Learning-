# Clean Plot Selection

## Use These In The Main Report

- `fig03_archetype_embedding_clean`: cleaner method figure with numbered archetype centres. Use instead of the older crowded `fig03_archetype_embedding_overview`.
- `fig06_predicted_vs_actual_team_success_clean`: fixed team-name encoding and clearer Leave-One-Competition-Out context. Use instead of the older `fig06`.
- `fig08_squad_template_outfield_balance_clean`: outfield-only squad balance without an empty goalkeeper tick. Use instead of the older `fig08`.
- `fig09_formation_fit_scores_clean`: explicitly framed as a role-slot diagnostic. Use instead of the older `fig09`.
- `fig10_goalkeeper_archetypes_clean`: feature-difference goalkeeper summary plus clean table. Use instead of the older count/minutes-only `fig10`.

## Use These In The Presentation

- `slide_named_player_archetype_pca`: intuitive named-player interpretation map.
- `slide_representative_archetypes_pca`: one representative player per archetype, useful as backup.
- `slide_predicted_vs_actual_team_success`: clean team-success model diagnostic.
- `slide_squad_template_balance`: simplified outfield squad-template balance.
- `slide_formation_fit_scores`: formation role-slot fit, with diagnostic-only caveat.

## Appendix Only

Use enhanced StatsBomb, action-value/xT, counterfactual, value-data, and deep-dive figures only when discussing validation or future work. They should not replace the stable Wyscout 18-archetype method.

## Do Not Use Unless Debugging

Do not use older crowded or ambiguous versions from `outputs/report_ready/figures/` when a cleaned version exists in `figures_clean/`.
