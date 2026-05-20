# Team Composition Modelling Report

## Scope

This is an association and explanation analysis, not causal proof and not a betting or gambling model. No betting odds are used.

The archetype labels come from unsupervised Wyscout event clustering and human interpretation. Team sample size is limited, so results should be treated cautiously.

## Data

- Domestic team-competition rows: 98
- Competitions used for domestic modelling: England, France, Germany, Italy, Spain
- Composition features used by models: 67
- Main target: `points_per_match`
- Secondary targets: `goal_difference_per_match`, `rank_percentile`

Tournament rows are built and retained in the composition table, but excluded from the default domestic model.

## Top vs Bottom Archetype Patterns

Largest top-vs-bottom differences:

- `possession_progressor_share`: top-minus-bottom 0.300
- `minutes_share_long_ball_aerial_stopper`: top-minus-bottom -0.138
- `minutes_share_secure_possession_centre_back`: top-minus-bottom 0.128
- `minutes_share_possession_fullback`: top-minus-bottom 0.100
- `archetype_diversity_shannon`: top-minus-bottom -0.083
- `wide_creator_share`: top-minus-bottom -0.075
- `creative_attacker_share`: top-minus-bottom 0.063
- `minutes_share_creative_shooting_forward`: top-minus-bottom 0.057

Strongest correlations with success metrics:

- `possession_progressor_share`: r=0.698
- `minutes_share_possession_fullback`: r=0.666
- `minutes_share_long_ball_aerial_stopper`: r=-0.603
- `minutes_share_secure_possession_centre_back`: r=0.591
- `minutes_share_creative_inside_forward`: r=0.580
- `creative_attacker_share`: r=0.447
- `minutes_share_duel_heavy_target_striker`: r=-0.435
- `minutes_share_creative_shooting_forward`: r=0.434

## Model Results

Best points-per-match model by MAE:

- Model: random_forest
- Validation: leave_one_competition_out
- MAE: 0.277
- RMSE: 0.343
- R2: 0.469

Baseline on the same validation:

- MAE: 0.373
- RMSE: 0.471
- R2: -0.000

Improves on baseline by MAE: yes.

## Associated Features

Most prominent model features:

- `share_possession_fullback`: coefficient 0.058
- `count_duel_heavy_wide_forward`: coefficient -0.055
- `count_possession_fullback`: coefficient 0.055
- `minutes_share_advanced_creative_midfielder`: coefficient -0.047
- `share_conservative_long_ball_fullback`: coefficient -0.045
- `share_long_ball_aerial_stopper`: coefficient -0.045
- `defender_minutes_share`: coefficient -0.043
- `count_wide_crossing_midfielder`: coefficient -0.043
- `minutes_share_long_ball_aerial_stopper`: coefficient -0.041
- `count_long_ball_aerial_stopper`: coefficient -0.039

## Stability And Uncertainty

Leave-One-Competition-Out validation is the main check because it tests whether associations transfer across domestic leagues. KFold is secondary. With only 98 domestic team-competition rows, R2 and feature importance can move around, so the results should be interpreted as weak-to-moderate evidence unless improvements over baseline are consistent.

## Limitations

- Association, not causal proof.
- No betting odds are used.
- Archetype labels are human interpretations of unsupervised clusters.
- Domestic team sample is small.
- Wyscout public data covers one season/tournament slice rather than many seasons.
- Team quality is influenced by player quality, coaching, injuries, tactics, and schedule strength, not only archetype composition.

## Readiness For Phase 4

Review these Phase 3 results first. If the associations are meaningful enough for the project report, proceed to Phase 4 dream-team/current-player matching. If the results are weak or unstable, revise team-level features before dream-team work.

## Phase 3.2 Robustness Addendum

Phase 3.2 reran robustness diagnostics before any Phase 4 matching work. The full Random Forest still beat the mean baseline under Leave-One-Competition-Out validation: MAE 0.276, RMSE 0.341, R2 0.474 versus baseline MAE 0.373.

The reduced grouped-feature model also beat baseline using only 12 role/balance features. Its best Leave-One-Competition-Out row was Gradient Boosting with MAE 0.253, RMSE 0.329, and R2 0.513.

A 100-run shuffled-target null test was materially weaker than the real model: real R2 0.474 versus mean null R2 -0.153, with no shuffled run matching the real R2.

The result is still association evidence, not causal proof. Held-out Germany and Spain are weaker than England, France, and Italy, so Phase 4 should proceed only as an exploratory scouting/matching phase with cautious claims.

See `docs/TEAM_SUCCESS_ROBUSTNESS_REPORT.md` for the full diagnostic tables and caveats.
