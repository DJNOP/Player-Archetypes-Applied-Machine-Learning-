# Latest Output Selection

The GitHub-facing project uses `outputs/final_plots/` for figures.

`outputs/latest/` is now metadata-only:

- `outputs/latest/README_LATEST.md`
- `outputs/latest/manifests/latest_curated_manifest.csv`
- `outputs/latest/manifests/stable_metrics_snapshot.csv`

## Use For Report And Presentation

- Main figure package: `outputs/final_plots/`
- Slide PNGs: `outputs/final_plots/presentation/`
- Report PNGs: `outputs/final_plots/png/`
- Report PDFs: `outputs/final_plots/pdf/`
- Figure descriptions: `outputs/final_plots/manifest.csv`

## Ignore For GitHub Workflow

Old local folders under `outputs/latest/figures/`, `outputs/latest/tables/`, `outputs/latest/reports/`, and `outputs/latest/presentation/` are not part of the slim GitHub workflow. If they exist locally, treat them as archived development material.

## Labelling Convention

Named player labels refer to player-team-season snapshots, for example `Lionel Messi (Barcelona, 2017/18)`. Team labels refer to team-season snapshots, for example `Atletico Madrid (La Liga 2017/18)`.
