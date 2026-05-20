# Team Success Robustness Report

## Scope

This Phase 3.2 check tests whether the Phase 3.1 team-composition result survives stricter validation. It is association analysis, not causal proof, and it is not a betting or gambling model. No betting odds are used.

Random Forest can overfit, feature importance is suggestive rather than definitive, and the sample is small: 98 domestic team-competition rows across 5 leagues.

## Data And Features

- Domestic rows: 98
- Competitions: England, France, Germany, Italy, Spain
- Full feature set: 67 composition features
- Reduced grouped feature set: 12 features
- Targets: `points_per_match`, `goal_difference_per_match`, `rank_percentile`

The reduced model keeps grouped role and balance features only. It avoids the full set of individual archetype count/share columns.

## Main Robustness Results

Full Random Forest with Leave-One-Competition-Out:

- MAE: 0.277
- RMSE: 0.343
- R2: 0.469
- Baseline MAE: 0.373
- Beats baseline by MAE: yes

Best non-baseline full model:

- Model: random_forest
- Validation: leave_one_competition_out
- MAE: 0.277
- RMSE: 0.343
- R2: 0.469

Reduced grouped-feature best model:

- Model: gradient_boosting
- Validation: leave_one_competition_out
- Features: 12
- MAE: 0.258
- RMSE: 0.330
- R2: 0.509
- Baseline MAE: 0.373
- Beats baseline by MAE: yes

Bootstrap summary:

- random_forest: MAE 0.273 +/- 0.027, R2 0.484 +/- 0.108
- elasticnet: MAE 0.274 +/- 0.030, R2 0.483 +/- 0.089
- ridge: MAE 0.284 +/- 0.032, R2 0.438 +/- 0.103
- baseline_mean: MAE 0.377 +/- 0.030, R2 -0.030 +/- 0.043

## Null Target Test

The Random Forest was refit with `points_per_match` shuffled across teams 100 times using the same Leave-One-Competition-Out structure.

- Real R2: 0.469
- Mean shuffled-target R2: -0.146
- Best shuffled-target R2: 0.104
- R2 p-value, share of shuffled runs >= real: 0.000
- MAE p-value, share of shuffled runs <= real: 0.000

Stronger than shuffled-target null by R2 at p <= 0.05: yes.

## Stable Features

Most stable Random Forest importance features across held-out leagues and bootstrap samples:

- `possession_progressor_share`: mean importance 0.031, top-10 rate 0.83, mean rank 10.0
- `share_possession_fullback`: mean importance 0.024, top-10 rate 0.83, mean rank 10.4
- `defender_minutes_share`: mean importance 0.003, top-10 rate 0.77, mean rank 15.0
- `minutes_share_creative_inside_forward`: mean importance 0.001, top-10 rate 0.43, mean rank 23.0
- `minutes_share_crossing_chance_creation_fullback`: mean importance 0.001, top-10 rate 0.43, mean rank 16.1
- `top_11_minutes_share`: mean importance 0.000, top-10 rate 0.43, mean rank 28.2
- `minutes_share_possession_fullback`: mean importance 0.002, top-10 rate 0.40, mean rank 25.6
- `top_15_minutes_share`: mean importance -0.000, top-10 rate 0.40, mean rank 31.5
- `minutes_share_duel_heavy_wide_forward`: mean importance 0.001, top-10 rate 0.37, mean rank 26.1
- `share_creative_inside_forward`: mean importance 0.002, top-10 rate 0.33, mean rank 21.5

## League Influence

Held-out competition performance for points-per-match Random Forest:

- England: MAE 0.215, RMSE 0.283, R2 0.668
- France: MAE 0.224, RMSE 0.271, R2 0.641
- Germany: MAE 0.333, RMSE 0.398, R2 0.010
- Italy: MAE 0.276, RMSE 0.318, R2 0.636
- Spain: MAE 0.344, RMSE 0.424, R2 0.179

These results are not fully driven by one league if most held-out competitions retain reasonable errors, but weak held-out leagues should be treated as warning signs.

## Largest Errors

Largest absolute residuals for points-per-match Random Forest:

- Wolfsburg (Germany): actual 0.971, predicted 1.882, residual -0.912
- Las Palmas (Spain): actual 0.579, predicted 1.470, residual -0.891
- Atl\u00e9tico Madrid (Spain): actual 2.079, predicted 1.246, residual 0.833
- Real Sociedad (Spain): actual 1.289, predicted 2.005, residual -0.715
- Southampton (England): actual 0.947, predicted 1.634, residual -0.686
- Manchester City (England): actual 2.632, predicted 1.982, residual 0.650
- Schalke 04 (Germany): actual 1.853, predicted 1.228, residual 0.625
- Hellas Verona (Italy): actual 0.658, predicted 1.254, residual -0.596
- Monaco (France): actual 2.105, predicted 1.537, residual 0.569
- Juventus (Italy): actual 2.500, predicted 1.959, residual 0.541

## Relation To Phase 3.1

Phase 3.1 reported Random Forest LOGO MAE 0.277, RMSE 0.343, and R2 0.469. The prior top permutation features included `share_possession_fullback`, `possession_progressor_share`, `defender_minutes_share`.

## Decision Before Phase 4

Phase 4 dream-team/current-player matching is justified as an exploratory next step if the project accepts association evidence rather than causal claims. The evidence is promising because the full model beats the baseline and the null test is materially worse, but the small sample and Random Forest overfitting risk mean Phase 4 should keep confidence language cautious.

## Phase 4.1 Follow-Up

Phase 4.1 has translated these associations into squad-construction templates and available-data historical Wyscout candidate selections. The output should be read as: "what mix of archetypes resembles successful teams in this dataset?" It should not be read as causal proof or as a current world dream team.

A documented current player-feature dataset is still required before any Phase 4.2 current-player matching claim.
