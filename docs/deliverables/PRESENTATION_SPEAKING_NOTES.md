# Presentation Speaking Notes

## Data Overview

The project starts from Wyscout event data. Each raw row is an action: a pass,
shot, duel, tackle, clearance, interception, cross, and so on. We do not cluster
raw events directly. We first aggregate them into player snapshots.

## Pipeline

The pipeline is: raw events, player features, frozen player archetypes, team
composition, team-success model, then squad and role-balance interpretation.
The main unit for clustering is a player-team-season snapshot.

## Named-Player Archetype Map

This plot is a 2D PCA summary. The labels are examples, not the whole dataset.
When I say Messi or Ronaldo here, I mean their specific team-season snapshot in
the data, not their whole career.

## Archetype Feature Profiles

The heatmap explains what makes each archetype different. For example, one
profile may stand out for shooting and attacking duels, while another stands
out for passing and possession security.

## Top vs Bottom Team Differences

This compares stronger and weaker teams by archetype composition. It is a
descriptive association: it shows patterns in the data, not a claim that simply
adding one profile causes success.

## Model Beats Baseline

The team model predicts points per match better than a mean baseline under
Leave-One-Competition-Out validation. This supports the idea that archetype
composition contains useful team-level information.

## Predicted vs Actual

Each point is a team-season. The diagonal is perfect prediction. Labelled teams
are the largest residuals, which helps show where the model struggles.

## Squad / Formation / Goalkeepers

The squad template is a role-balance diagnostic. Formation fit is also a
role-slot diagnostic, not a tactical model. Goalkeepers are shown separately
because public data does not include enough shot-stopping detail.

## Appendix: StatsBomb Validation

StatsBomb gives an external event-data check. Enhanced feature mapping improved
the validation, but StatsBomb is still validation rather than a replacement for
the Wyscout training source.

## Appendix: Action-Value / xT

Action value asks not just how often a player acts, but how much threat their
actions add. It is promising, especially for soft profiles, but it stays as an
advanced appendix rather than replacing the main method.
