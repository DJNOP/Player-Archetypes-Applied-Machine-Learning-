# Project Method Resume

## Question

The project asks whether event-derived player profiles can describe football
roles in an interpretable way, and whether a team's mix of those profiles is
associated with team success.

## Data

The main source is Wyscout open event data. The raw rows are football actions,
but the main modelling table is built after aggregation. Outfield players are
represented as player-team-competition/season snapshots, such as Lionel Messi
(Barcelona, 2017/18). Teams are represented as team-competition/season
snapshots, such as Manchester City (Premier League 2017/18).

## Features

Events are aggregated into tabular player features: passing volume and accuracy,
shooting, goals, dribbles, duels, defensive actions, recoveries, clearances,
crossing, long passing, and related per90/ratio features.

## Clustering

The main method clusters outfield player snapshots, then freezes 18 Wyscout
archetype labels. These labels are human-readable interpretations of
unsupervised clusters, not official positions. Goalkeepers are clustered
separately because their data and role are different.

## Why 18 Archetypes

The 18-archetype setup was kept because it balances interpretability and
granularity. Larger/richer branches added detail, but they were harder to
interpret or not robust enough to replace the stable method.

## Team-Success Modelling

Player archetype minutes are aggregated into team-season composition features.
The team model predicts/explains points per match using cross-validation,
especially Leave-One-Competition-Out validation. The model beats a simple
baseline, but this is association analysis rather than causal proof.

## Robustness and Extensions

Robustness checks, null tests, and branch comparisons support the stable
Wyscout method. StatsBomb is used as external event-data validation. FBref
supports scale and current-player matching. Action-value/xT soft profiles are
a strong appendix direction, but not the main hard-archetype method.

## Limitations

The sample of domestic team-season rows is small. Archetype labels are
interpretations of clusters. Public goalkeeper data lacks shot-stopping quality.
The team model does not prove causality, transfer feasibility, coaching effects,
or guaranteed future performance.
