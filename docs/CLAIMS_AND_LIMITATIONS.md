# Claims And Limitations

The final model uses Wyscout event data aggregated into outfield player snapshots. The 18 archetypes are descriptive role profiles, not permanent player identities.

The team-success model evaluates associations between archetype composition and points per match using Leave-One-Competition-Out validation. It does not prove causality, transfer value, or tactical superiority.

Because the main task is regression, MAE, RMSE, and R2 are the primary validation metrics. ROC/AUC is only an auxiliary diagnostic after converting the target to a top-quarter label. The null/permutation validation is useful as a sanity check against random target structure, not as a new modelling claim.

Goalkeepers, xT/action-value, StatsBomb validation, Superliga/Sportmonks, and combined-data diagnostics are excluded from the final visible story to keep the main claim focused and defensible.
