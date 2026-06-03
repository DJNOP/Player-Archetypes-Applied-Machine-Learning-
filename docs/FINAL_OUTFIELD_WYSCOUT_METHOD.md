# Final Outfield Wyscout Method

The final visible project is outfield-Wyscout-only.

Wyscout is event data: raw rows are football actions such as passes, shots, duels, tackles, interceptions, clearances, and crosses. The model does not cluster individual raw actions. Events are aggregated into outfield player-team-season/competition snapshots.

Those outfield snapshots are clustered into 18 frozen archetypes. Teams are represented by archetype minutes shares, and team success is evaluated with Leave-One-Competition-Out validation against points per match.

The main prediction task is regression, so MAE, RMSE, and R2 are the main validation metrics. The null/permutation check compares the real Random Forest LOGO R2 with random target structure. ROC/AUC is only auxiliary because it requires converting points per match into a top-quarter classification label.

Results are associations, not causal transfer advice.

Goalkeepers are excluded from the final main story because the public data does not provide the shot-stopping and cross-claiming detail needed for a proper goalkeeper model. xT/action-value is excluded to keep the main method focused. Superliga/Sportmonks is excluded from the main story because domain-shift diagnostics showed it should not be merged with Wyscout training rows.
