# Football Player Archetypes from Event Data

Applied Machine Learning project on football player archetypes, squad composition, and team-success associations.

## Project Question

Can event data be aggregated into interpretable player-role archetypes, and can a team's archetype mix help explain team success?

## Data And Method

The main source is Wyscout open event data. Raw rows are football actions such as passes, shots, duels, carries, tackles, interceptions, clearances, and crosses. The main ML input is not raw events directly:

`raw events -> player-team-season snapshots -> frozen player archetypes -> team-season composition -> team-success model`

The stable report method uses:

- 18 frozen Wyscout outfield archetypes
- 2 goalkeeper archetypes handled separately
- team-composition modelling with robustness checks
- appendix validation from StatsBomb, FBref, action-value/xT, and other exploratory branches

The results are associative, not causal, and do not claim that a squad change guarantees better performance.

## Slim Repository Structure

```text
src/                    Core Python modules
scripts/                Reproducible pipeline, plotting, audit, and cleanup scripts
tests/core/             Default GitHub-ready regression tests
tests/historical/       Preserved phase tests for local archaeology
docs/                   Core project documentation
outputs/final_plots/    Final PNG/PDF/SVG figures for report and presentation
outputs/latest/         Local curated current outputs and manifests
local_archive/          Local ignored archive of old phase outputs/docs/scripts
```

Large datasets and generated intermediates are intentionally kept out of Git.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Optional branches may require packages listed in `requirements-optional.txt`.

## Run Tests

```bash
python -m pytest -q
```

The default suite runs `tests/core/`. It verifies that the frozen Wyscout table still has 1,971 player snapshots, 18 outfield archetypes, the accepted stable team-model metric, final plots, manifests, and Git ignore policy.

## Reproduce Final Outputs

Inspect the stable reproduction plan:

```bash
python scripts/99_reproduce_final_outputs.py --dry-run
```

The clean everyday figure folder is:

```text
outputs/final_plots/
```

`outputs/final_plots/` is prebuilt for the GitHub-ready project. Regenerating it from scratch requires the local processed data and some archived intermediate outputs.

## What Is Not Included In Git

The repository excludes raw/downloaded data, processed data, archives, experimental generated outputs, cache files, and local virtual environments. See `.gitignore` and `docs/pre_github_cleanup/GITHUB_REPO_POLICY.md`.

## Limitations

Archetype labels are human interpretations of unsupervised clusters. Team-success modelling uses a small team-season sample and should be read as association, not causal proof. StatsBomb and FBref are useful validation/support sources, but they do not replace the stable Wyscout training source.
