# Local Cleanup Report

The pre-GitHub local cleanup moved old development artifacts into `local_archive/`. Nothing was permanently deleted.

## What Was Moved

- Old generated output folders
- Old phase-specific documentation
- Old experimental scripts
- Optional source modules used only by archived branches
- Historical phase tests

## Current GitHub-Facing Outputs

- `outputs/final_plots/`: final report and presentation figures
- `outputs/latest/README_LATEST.md`: short metadata note
- `outputs/latest/manifests/`: current manifests and stable metric snapshot
- `outputs/deliverables/manifests/`: legacy deliverables metadata only

## Local-Only Material

`local_archive/` is ignored by Git. It is useful only if you want to inspect old phase branches locally.

The GitHub repository intentionally excludes raw datasets, processed data, old phase outputs, notebooks, local archives, and historical tests.
