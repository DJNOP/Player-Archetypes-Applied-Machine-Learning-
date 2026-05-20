# Final Project Summary

## Research Question

Can event-derived player archetypes help explain successful squad composition, and can those associations be translated into an interpretable squad-construction framework?

This project treats the answer as association evidence, not causal proof or betting prediction.

## Data Sources

- StatsBomb Open Data was used as the first event-data prototype.
- Wyscout public data became the main player-archetype source because it provides event actions and player metadata in the same ecosystem.
- FBref Big 5 player-season data was used as validation and recent-player candidate input only.

Wyscout competitions processed for the final archetype foundation:

- England
- France
- Germany
- Italy
- Spain
- World_Cup
- European_Championship

## Main Dataset Decision

Wyscout is the main source because the project needs event-level actions for football archetypes. FBref has larger historical scale, but the available processed advanced player features are too incomplete for the main archetype system, especially possession/carrying and detailed goalkeeper information.

## Method Pipeline

1. Build Wyscout player-team-competition event features.
2. Exclude goalkeepers and freeze 18 outfield archetypes with manual labels.
3. Aggregate outfield archetype shares by team and competition.
4. Model domestic team success with simple interpretable models and cross-validation.
5. Robustness-check the result with Leave-One-Competition-Out, KFold, repeated KFold, bootstrap, and shuffled-target null tests.
6. Translate successful-team associations into squad templates.
7. Add separate goalkeeper archetypes and tactical formation fit.
8. Package outputs for final report and presentation.

## Outfield Archetypes

- Wyscout outfield rows used for frozen archetypes: 1,971.
- Final outfield archetypes: 18.
- Labels are manually frozen human interpretations of unsupervised clusters.
- Physical variables are used for interpretation, not clustering input.
- Nationality/country and betting/odds data are not used.

## Goalkeeper Archetypes

Goalkeepers are clustered separately because their action profiles are structurally different from outfield players.

- Goalkeeper feature rows: 270.
- Clustered goalkeeper rows at 450+ minutes: 151.
- Goalkeeper archetypes: 2.
- Labels:
  - Direct distribution goalkeeper.
  - Possession distribution goalkeeper.

The goalkeeper system is distribution/activity based. Shot-stopping features such as saves, shots against, save percentage, clean sheets, and cross-claiming are unavailable in the processed table and were not invented.

## Team-Composition Model Results

Domestic team rows used for main modelling: 98 across England, France, Germany, Italy, and Spain.

For `points_per_match` under Leave-One-Competition-Out validation:

- Baseline mean model: MAE 0.373, RMSE 0.471, R2 approximately 0.
- Full Random Forest: MAE 0.276, RMSE 0.341, R2 0.474.
- Reduced grouped-feature Gradient Boosting: MAE 0.258, RMSE 0.330, R2 0.509.

Stable associated features included possession fullbacks, possession progressors, defender minutes share, and crossing chance-creation fullbacks.

## Robustness Checks

The shuffled-target null test strongly underperformed the real model:

- Real Random Forest R2: 0.474.
- Mean shuffled-target R2: -0.153.
- Best shuffled-target R2: 0.085.
- Null p-value for shuffled R2 at least as good as real R2: 0.000.

Results are promising, but the sample is small and league transfer is uneven, especially for Germany and Spain.

## Squad Template Result

The model-informed squad template emphasizes:

- possession fullbacks
- secure possession centre backs
- defensive possession midfielders
- high-volume possession progressors
- creative shooting forwards

Candidate squads are exploratory. Available-data selections come from historical Wyscout data. Recent-player selections come from FBref 2024-25 aggregate data and must not be described as a true current dream team.

## Formation Fit Result

Formation fit is a role-slot balance diagnostic, not a coach model.

Best XI role-fit formations:

- Available-data XI: 4-3-3 tied with 4-2-3-1, score 0.909.
- Recent-player XI: 4-3-3 tied with 4-2-3-1, score 0.909.

The main weak/missing role in the best XI fits is one additional natural centre back.

## Method Deep Dive

The Phase 6.1 methodological deep dive supports keeping the stable report foundation unchanged.

- Wyscout remains the best archetype-discovery source because it has event-level action detail.
- FBref has more rows, but weaker overlap with the event/detail needed for archetype discovery.
- Feature ablation supports event actions plus interpretable ratios as the best practical feature direction.
- The 18 frozen Wyscout outfield archetypes have the best stability and reportability tradeoff.
- A 30-archetype version may be useful for future scouting-app work, but it is less stable and needs manual label review.
- 45/60-archetype versions are too fragmented with the current open-data sample.
- PyTorch stays appendix-only: it improved some geometry metrics, but interpretability and role purity were not strong enough to replace the classical method.

## Advanced Action-Value Extension

Phase 8 tested an Expected Threat-style action-value extension. The xT grid validation supported the 12x8 grid: values were finite, spatially sensible, and player rankings were stable across grid sizes.

The action-value branch improved the team-success association most clearly through soft profiles. In the action-value validation branch, stable 18 hard archetypes reached LOGO MAE 0.275 and R2 0.465, while action-value soft profiles reached MAE 0.244 and R2 0.590. However, hard action-value clusters were too overlapping for report-ready labels, with low silhouette and many overlap-risk flags.

Therefore action value is included as an advanced appendix and future-work direction. It does not replace the stable 18-archetype foundation.

## Enhanced StatsBomb External Validation

StatsBomb Open Data was added as an independent external-validation source, not as replacement training data. The first expanded StatsBomb branch increased coverage to 1,575 player snapshots, but feature overlap with Wyscout remained the bottleneck.

The enhanced StatsBomb branch derived comparable zone/location, possession-chain, action-value, and sparse 360-context features. This improved the Wyscout-overlap feature count from 17 to 48 and moved assignment confidence from high 0 / medium 741 / low 834 to high 816 / medium 590 / low 169.

This strengthens the appendix validation and named-player presentation material. It still does not change the main method because many of the added StatsBomb features are proxy-derived and the frozen Wyscout labels were not retrained.

## Honest Claims

- Wyscout event archetypes produce interpretable outfield player profiles.
- Team-level archetype composition beats a simple baseline in cross-validation.
- Robustness checks suggest the result is stronger than shuffled-target chance.
- Squad templates provide an interpretable scouting framework.
- Enhanced StatsBomb validation supports the football plausibility of the frozen Wyscout archetype language.

## Non-Claims

- This is not causal proof that a given archetype causes team success.
- This is not a betting or gambling model.
- The recent-player XI is not a verified current dream team.
- Tactical fit is not a real coach model.
- Goalkeeper archetypes are incomplete without shot-stopping data.
- StatsBomb does not replace Wyscout as the main training source in this report.

## Limitations

- Team sample size is limited: 98 domestic rows.
- Archetype labels are human interpretations of unsupervised clusters.
- FBref aggregate features overlap only partially with Wyscout event archetypes.
- Recent-player matching uses thin feature overlap and should be treated as approximate.
- Enhanced StatsBomb validation uses partly proxy-derived feature mappings, so it is external support rather than feature parity.
- Formation fit ignores coach, opponent, injuries, match state, player availability, and tactical instructions.
