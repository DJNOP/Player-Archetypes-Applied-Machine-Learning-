# Football Player Archetypes from Event Data

Applied Machine Learning project on football player archetypes, squad composition, and team-success associations.

## Project Question

Can open football event data be aggregated into interpretable player-role archetypes, and can a team's archetype mix help explain team success?

## Data Pipeline

The main source is Wyscout open event data. Raw rows are actions such as passes, shots, duels, carries, tackles, interceptions, clearances, and crosses.

The modelling pipeline is:

```text
raw Wyscout events -> player-team-season snapshots -> frozen archetypes -> team-season composition -> team-success model
```

The stable method uses 18 frozen Wyscout outfield archetypes. Goalkeepers are handled separately with a small two-archetype extension. StatsBomb, FBref, action-value/xT, counterfactuals, and value-data tooling are validation or future-work material, not replacements for the main method.

## GitHub-Facing Structure

```text
src/                          Core Python modules
scripts/                      Reproducible pipeline, plotting, audit, and cleanup scripts
tests/core/                   Default GitHub-ready tests
docs/                         Final/core documentation
outputs/final_plots/          Main figure package: PNG, PDF, SVG, and presentation PNGs
outputs/latest/README_LATEST.md
outputs/latest/manifests/     Current metadata and stable metric snapshot
outputs/deliverables/manifests/
local_archive/                Local-only ignored archive, not part of GitHub
```

Raw data, external downloads, processed data, notebooks, old phase outputs, local archives, and historical tests are intentionally excluded from Git.

## Final Figures

Use `outputs/final_plots/` as the single source of truth for report and presentation figures:

- `outputs/final_plots/png/`
- `outputs/final_plots/pdf/`
- `outputs/final_plots/svg/`
- `outputs/final_plots/presentation/`
- `outputs/final_plots/manifest.csv`

`outputs/latest/` is kept only for `README_LATEST.md` and manifests. `outputs/deliverables/` is kept only for manifests.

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

The default suite runs `tests/core/` and checks the frozen Wyscout row count, frozen archetype count, stable RF LOGO R2, final plot package, README wording, and Git ignore policy.

## Reproduction Note

The slim GitHub repository does not include raw, external, or processed datasets. Locally, with the data folders present, inspect the stable reproduction plan with:

```bash
python scripts/99_reproduce_final_outputs.py --dry-run
```

## Limitations

The results are associative, not causal. Archetype names are human interpretations of unsupervised clusters. Team-success modelling uses a small team-season sample and should not be read as a transfer guarantee or betting model. No betting or odds data are used.
