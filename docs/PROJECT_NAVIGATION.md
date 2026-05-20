# Project Navigation

This is the GitHub-facing layout after the local cleanup.

## Use These Folders

- `outputs/final_plots/`: main report and presentation figures.
- `outputs/final_plots/png/`: PNG exports for reports, notebooks, and GitHub browsing.
- `outputs/final_plots/pdf/`: PDF exports for the written report.
- `outputs/final_plots/presentation/`: slide-ready PNGs.
- `outputs/final_plots/manifest.csv`: figure descriptions and intended use.
- `outputs/latest/README_LATEST.md`: short note on current metadata.
- `outputs/latest/manifests/`: current manifests and stable metric snapshot.
- `outputs/deliverables/manifests/`: legacy deliverables metadata only.
- `docs/WHAT_TO_USE_FOR_REPORT.md`: report figure shortlist.
- `docs/WHAT_TO_USE_FOR_PRESENTATION.md`: slide-order guide.

## Local-Only Folders

- `data/raw/`, `data/external/`, and `data/processed/` are local and ignored.
- `local_archive/` is local and ignored. It may contain old phase outputs, old docs, historical scripts, and historical tests if available.
- `tests/historical/` is local/ignored and not part of the default GitHub test suite.

## What Not To Expect In GitHub

The GitHub repository intentionally does not include raw datasets, processed data, old experimental output folders, notebooks, or local archives.

## Reproduction And Tests

Run the default GitHub-ready tests:

```bash
python -m pytest -q
```

If the local data folders are present, inspect the stable reproduction plan:

```bash
python scripts/99_reproduce_final_outputs.py --dry-run
```

## Main Method Reminder

The main method remains the frozen 18-archetype Wyscout outfield system. StatsBomb, FBref, action-value/xT, value-data tooling, and counterfactual team-building are validation or future-work material.
