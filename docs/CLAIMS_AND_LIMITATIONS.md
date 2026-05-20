# Claims And Limitations

## What This Project Can Claim

- The project builds interpretable football player archetypes from Wyscout public event data.
- The final outfield foundation contains 18 manually frozen Wyscout archetype labels.
- Goalkeepers are handled separately with 2 distribution-oriented archetypes.
- Domestic team-composition features show association with team success above a mean baseline.
- Robustness checks, including shuffled-target null tests, support that the team-composition signal is not just random noise in this sample.
- Squad templates translate the association evidence into a readable squad-construction framework.
- Tactical formation fit measures role-slot coverage and balance.
- Enhanced StatsBomb external validation supports the plausibility of the frozen Wyscout archetype language.

## What This Project Must Not Claim

- This is association, not causal proof.
- It does not prove that adding a given archetype will cause a team to win.
- It is not a betting, odds, gambling, or wagering model.
- It is not an objectively best possible football team generator.
- The FBref-derived recent-player XI is not a verified current dream team.
- Tactical fit is not a real coach model.
- Goalkeeper archetypes are not full goalkeeper evaluations because shot-stopping data is unavailable.
- StatsBomb does not replace Wyscout as the main training source or prove the frozen labels are universally optimal.

## Data Limitations

- Wyscout is event-level and football-rich, but limited in historical scale.
- FBref has larger scale, but weaker feature detail in this project.
- The processed FBref advanced features have limited overlap with Wyscout event archetypes.
- Recent-player matching is approximate because only a small number of FBref aggregate features overlap with Wyscout prototype features.
- Enhanced StatsBomb validation improved feature overlap from 17 to 48, but many added features are derived proxies rather than exact Wyscout equivalents.
- StatsBomb 360 context was useful as an availability proof, but only 8 usable files were cached and the resulting features remain sparse/optional.

## Modelling Limitations

- Archetype labels are human interpretations of unsupervised clusters.
- The domestic team-success sample has 98 team-competition rows.
- Cross-validation is necessary, but it cannot remove all overfitting risk.
- Random Forest and Gradient Boosting feature importances are suggestive, not definitive.
- League transfer is uneven across held-out competitions.
- Phase 6.1 deep-dive experiments support the 18-archetype choice for the final report.
- PyTorch autoencoder embeddings were tested but not promoted because interpretability and role purity were not strong enough.
- 30+ archetype versions are future work, not the stable report foundation.
- Some deep-dive sensitivity scripts used reduced runtime budgets where full null-test loops were too slow.

## Goalkeeper Limitations

- The goalkeeper feature table supports distribution and activity profiles.
- Saves, shots against, save percentage, goals against, clean sheets, and cross-claiming are unavailable and were not invented.
- GK labels should be treated as working labels.

## Tactical And Coach Limitations

- Formation fit checks whether archetype roles fill formation slots.
- It does not model tactical instructions, opposition, injuries, match state, player chemistry, or coach preference.
- Coach tactical profiles are a placeholder template only until reliable sourced labels are added.

## Data Exclusions

- No betting odds or gambling data were used.
- Nationality/country is not used as a clustering or matching input.
- Team success, standings, points, and rank are excluded from player matching inputs.
