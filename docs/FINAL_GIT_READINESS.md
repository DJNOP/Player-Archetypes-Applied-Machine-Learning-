# Final Git Readiness

The repository has been slimmed for GitHub.

## Ready Checks

- Default tests are in `tests/core/`.
- `python -m pytest -q` runs the core suite.
- `outputs/final_plots/` exists and is the main figure package.
- `outputs/latest/manifests/stable_metrics_snapshot.csv` records the accepted stable metrics.
- `local_archive/` is local-only and ignored.
- `data/raw/`, `data/external/`, and `data/processed/` are ignored.
- Old phase outputs and historical tests are not part of the GitHub-facing workflow.

## Stable Metrics

- Wyscout player snapshots: 1,971
- Frozen Wyscout outfield archetypes: 18
- Stable RF LOGO R2: 0.474359

## GitHub Figure Package

Use `outputs/final_plots/`:

- `png/`
- `pdf/`
- `svg/`
- `presentation/`
- `manifest.csv`

## Notes

The slim GitHub repository is intended for reading, presentation, and core validation. Full historical development artifacts are preserved locally under `local_archive/` when available.
