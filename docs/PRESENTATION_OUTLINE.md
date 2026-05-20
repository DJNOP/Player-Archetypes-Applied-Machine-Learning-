# Presentation Outline

## Slide 1: Motivation

- Football squads are built from complementary player roles.
- Goal: learn interpretable archetypes and ask whether squad composition relates to team success.
- Framing: association and explanation, not causal proof.

## Slide 2: Data

- Wyscout public event data is the main source.
- FBref Big 5 is validation/recent-player input only.
- No betting or gambling data.

## Slide 3: Pipeline Overview

- Player event features.
- Frozen outfield archetypes.
- Team composition aggregation.
- Team-success modelling and robustness checks.
- Squad templates, GK extension, tactical fit.

## Slide 4: Outfield Player Archetypes

- 1,971 Wyscout outfield rows.
- 18 frozen manual archetype labels.
- Show: `final_wyscout_archetype_pca_scatter.png`.
- Mention labels are human interpretations of unsupervised clusters.

## Slide 5: Archetype Profiles

- Show: `final_wyscout_archetype_feature_heatmap.png`.
- Highlight examples: possession fullback, secure possession centre back, high-volume possession progressor, creative inside forward.

## Slide 6: Team Composition

- 98 domestic team rows.
- Compare top, middle, bottom teams.
- Show: `team_archetype_top_bottom_heatmap.png`.

## Slide 7: Robustness Result

- Full Random Forest beats baseline under Leave-One-Competition-Out.
- Reduced grouped-feature models also beat baseline.
- Shuffled-target null test is much weaker.
- Show: `team_success_feature_importance_stability.png`.

## Slide 8: Why We Kept 18 Archetypes

- Tested 18, 30, 45, and 60 archetype granularities.
- 18 was most stable and most interpretable for the final report.
- 30 is useful future work, but less stable and needs manual label review.
- 45/60 were too fragmented and produced tiny clusters.
- PyTorch was not promoted because interpretability and role purity were weaker than needed.

## Slide 9: Squad Template

- Translate associations into a model-informed squad template.
- Emphasize possession fullbacks, secure centre backs, defensive possession midfielders, possession progressors.
- Show: `squad_template_comparison.png`.

## Slide 10: Candidate Squad

- Available-data historical XI with GK.
- Recent-player FBref XI is approximate and not a true current dream team.
- Reference tables:
  - `available_data_candidate_starting_xi_with_gk.csv`
  - `recent_candidate_starting_xi_with_gk.csv`

## Slide 11: Goalkeepers And Formation Fit

- 2 GK archetypes: direct distribution and possession distribution.
- Formation fit is role balance, not a coach model.
- Best fits: 4-3-3 and 4-2-3-1.
- Show: `formation_fit_score_comparison.png`.

## Optional Appendix Slide: Action-Value Extension

- Values actions with a 12x8 xT-style grid.
- Reliable top players look plausible after minutes/action filters.
- Soft action-value profiles improve team-success R2 in the validation branch.
- Not replacing the main method because hard action-value clusters overlap too much.

## Optional Appendix Slide: Enhanced StatsBomb Validation

- Independent event-data validation of the frozen Wyscout archetypes.
- Feature overlap improved from 17 to 48 after zone, possession-chain, action-value, and sparse 360 features.
- Confidence improved to 816 high-confidence assignments out of 1,575 StatsBomb snapshots.
- Use the named-player projection for presentation intuition.
- Still validation-only because some features are proxy-derived and Wyscout remains the main method.

## Slide 12: Limitations

- Association, not causal proof.
- Small team sample.
- FBref feature overlap is limited.
- GK shot-stopping unavailable.
- Coach/tactics data is only a future template.

## Slide 13: Conclusion

- Main contribution: interpretable player archetypes connected to squad composition.
- Team-composition signal is above baseline and robust to shuffled-target tests.
- Final package is ready for report writing and presentation.
