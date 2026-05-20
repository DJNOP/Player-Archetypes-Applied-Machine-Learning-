# Final Method Decision

## Final Chosen Method

The final report uses the stable Wyscout event-based archetype foundation:

- 18 frozen outfield archetypes with manual labels.
- Goalkeepers handled separately with 2 distribution-based labels.
- Team-composition modelling based on the frozen Wyscout outfield archetype shares.
- FBref used only for validation, scale comparison, and approximate recent-player candidate matching.

## Why 18 Wyscout Archetypes Remain Final

The Phase 6.1 method deep dive tested data sources, feature sets, clustering methods, archetype granularity, PyTorch embeddings, cluster stability, and downstream team-success sensitivity.

The 18-archetype version remains the final report version because it has the best balance of:

- stability
- interpretability
- cluster-size safety
- reportability
- downstream team-success usefulness

The 18-target granularity produced no tiny-cluster warning and had the strongest stability/report tradeoff.

## Why Not 30 Archetypes

The 30-archetype version is a credible future scouting-app direction because it adds football detail. However, it is less stable than 18, creates at least one small cluster below 25 players, and would need manual label review before any freeze.

It should be treated as future work, not a replacement for the current final report.

## Why Not 45 Or 60 Archetypes

The 45- and 60-archetype experiments produced tiny invalid clusters below 15 players. With the current open-data sample, those versions are too fragmented to trust as final archetypes.

## Why Not PyTorch As The Main Model

The PyTorch autoencoder improved some headline geometry metrics, with the best deep-dive silhouette around 0.245. However, interpretability and role purity were not strong enough to replace the classical clustering foundation.

PyTorch remains appendix-only.

## Action-Value Extension Decision

The action-value branch is the strongest advanced extension, especially as soft player profiles. The 12x8 xT grid was stable and spatially sensible, and action-value soft profiles improved the team-success association in the validation branch.

However, hard action-value archetypes are not clean enough to replace the frozen 18 labels. They have low silhouette and substantial overlap between clusters. For the final report, the stable hard archetypes remain the main method, while action-value soft profiles are included as an appendix and future-app direction.

A future scouting app could combine:

- stable hard archetype labels for interpretable role categories
- soft action-value profiles for hybridness and value-creation style
- reliability filters for player rankings

## Enhanced StatsBomb Validation Decision

Enhanced StatsBomb is now the strongest external-validation appendix. The validation branch increased StatsBomb-to-Wyscout feature overlap from 17 to 48 by deriving zone/location, possession-chain, action-value, and sparse 360-context features from StatsBomb Open Data.

Assignment confidence improved from high 0, medium 741, and low 834 in the expanded branch to high 816, medium 590, and low 169 after feature enhancement.

Wyscout remains the main source and training foundation. StatsBomb is not merged into the frozen archetype training data, and it does not replace the 18 Wyscout labels because the enhanced overlap still relies partly on proxy-derived features.

## How FBref Is Used

FBref has larger historical scale and is useful for validation and recent-player candidate matching. It is not the main archetype source because the current processed FBref features have weaker event/detail overlap than Wyscout.

The FBref-derived candidate squad must be described as recent-player evidence, not a verified current dream team.

## What Better Commercial Or Tracking Data Would Change

With richer commercial event or tracking data, the next version would add:

- off-ball movement
- pressure and pressing context
- carry/progression detail
- goalkeeper shot-stopping and cross-claiming
- tactical and formation context
- possession-phase and game-state features

Any new data source would still need the same checks used here: feature ablation, clustering method comparison, granularity search, stability testing, and downstream team-success sensitivity before freezing new labels.
