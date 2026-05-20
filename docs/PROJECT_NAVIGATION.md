# Project Navigation

## Final Deliverables

Use `outputs/deliverables/` as the clean final package.

- `outputs/deliverables/main_report/`: report figures, tables, LaTeX tables, captions, and core report docs.
- `outputs/deliverables/presentation/`: slide-friendly figures and a few backup tables.
- `outputs/deliverables/appendix/`: selected appendix figures, tables, and reports.
- `outputs/deliverables/project_audit/`: inventory, archive plan, and cleanup audit.
- `outputs/deliverables/manifests/deliverables_manifest.csv`: source-to-destination manifest.

## Folders To Use

- `outputs/report_ready/`: source package for polished report-ready assets.
- `outputs/final_report/`: stable final-report package and appendix package.
- `docs/WHAT_TO_USE_FOR_REPORT.md`: report asset shortlist.
- `docs/WHAT_TO_USE_FOR_PRESENTATION.md`: presentation asset shortlist.

## Experimental Folders

Deep dives, rich-feature branches, action-value branches, counterfactual branches, StatsBomb validation, and value-data ingestion outputs are experimental or appendix material. Selected assets are copied into `outputs/deliverables/`; use the original folders only when debugging or extending a branch.

## Data Folders Not To Touch

Do not delete or manually rewrite:

- `data/raw/`
- `data/external/`
- `data/processed/`

These hold raw, sourced, and processed datasets needed for reproducibility.

## Reproduction Scripts

Use:

```bash
python scripts/99_reproduce_final_outputs.py --dry-run
```

Use Phase 15 cleanup scripts to refresh deliverables, not to rerun modelling.

## Appendix/Future-Work Scripts

Scripts for rich features, action value, counterfactuals, StatsBomb expansion, and value-data ingestion are appendix or future-work tools. They should not become dependencies of the stable report unless a new decision phase explicitly promotes them.
