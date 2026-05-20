# Method Wording Snippets

## One-Sentence Project Summary

This project uses Wyscout event data to learn interpretable football player
archetypes and test whether team archetype composition is associated with team
success.

## Data Description

The raw data is event-based, with one row per football action. For modelling, I
aggregate those events into player-team-season snapshots and team-season
snapshots.

## Feature Engineering

Player features summarize passing, shooting, duels, defending, progression,
crossing, and related per90 or ratio measures.

## Clustering

The main clustering unit is an outfield player snapshot. The final method uses
18 frozen Wyscout archetypes, with goalkeepers handled separately.

## Team Modelling

Team models use minutes-weighted archetype composition features to model points
per match. The validation is cross-validated and association-based.

## Validation

The stable method is checked with robustness tests, null tests, external
StatsBomb validation, and appendix comparisons against richer features and
action-value profiles.

## Limitations Paragraph

The results should be read as interpretable associations, not causal proof.
Players and teams are snapshots, not permanent identities. Public data limits
goalkeeper and tracking context, and no transfer-market feasibility or coaching
effects are modelled.
