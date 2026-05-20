# Data Usage Explanation

The project starts from Wyscout open event data. The raw data is event-based:
each row is an action such as a pass, shot, duel, carry-like action, tackle,
interception, clearance, cross, recovery, foul, or similar football event.

The main machine-learning input is not the raw event table directly. Events are
aggregated into tabular player snapshots, then those player snapshots are
clustered into archetypes. A player snapshot means one player in one
team-competition/season context, for example:

- Lionel Messi (Barcelona, 2017/18)
- Cristiano Ronaldo (Real Madrid, 2017/18)

This matters because players are not treated as permanent career identities.
The same player can have different snapshots across teams, seasons, and
competitions.

For the team model, the unit changes again. Player archetype minutes are
aggregated into team-competition/season rows, for example:

- Manchester City (Premier League 2017/18)
- Atlético Madrid (La Liga 2017/18)

The team-success model is tabular after event aggregation. It uses team
composition features, such as the share of minutes played by different
archetype groups, to model points per match and related success metrics. These
relationships are predictive associations, not causal proof.

## Data Units

| data_unit                               | meaning                                                                       | example                                                                  | used_for                                                | important_note                                                           |
|:----------------------------------------|:------------------------------------------------------------------------------|:-------------------------------------------------------------------------|:--------------------------------------------------------|:-------------------------------------------------------------------------|
| raw event row                           | One football action from Wyscout event data.                                  | A pass, shot, duel, tackle, interception, clearance, cross, or recovery. | Feature engineering input.                              | The main ML models do not cluster raw event rows directly.               |
| player-match row                        | A temporary aggregation of one player in one match.                           | Messi's actions in one Barcelona match.                                  | Intermediate aggregation and quality checks.            | This is not the final clustering unit.                                   |
| player-team-competition/season snapshot | Events aggregated for one player in one team and competition/season context.  | Messi (Barcelona, 2017/18); Ronaldo (Real Madrid, 2017/18).              | Main outfield clustering unit.                          | Players are snapshots, not permanent career identities.                  |
| frozen archetype label                  | Human-readable interpretation of one frozen Wyscout outfield cluster.         | Creative inside forward; Defensive possession midfielder.                | Player interpretation and team-composition aggregation. | Labels interpret unsupervised clusters; they are not official positions. |
| team-competition/season row             | A team's archetype composition and success metrics in one competition/season. | Manchester City (Premier League 2017/18).                                | Team-success modelling.                                 | Team rows are season/competition snapshots.                              |
| team-success target                     | Outcome-style team metric used for association modelling.                     | Points per match; rank percentile.                                       | Regression target and robustness checks.                | This is association analysis, not causal proof or forecasting guarantee. |

## Source Roles

- Wyscout is the main event-level source and defines the frozen 18 outfield
  archetypes.
- Goalkeepers are handled separately because their event profile and missing
  shot-stopping data make them different from outfield players.
- StatsBomb is external event-data validation, not a replacement training set.
- FBref is aggregate/recent-player support.
- Action-value/xT is an appendix extension for richer interpretation.
