# Post-GitHub Cleanup Report

The GitHub-facing repository now treats `outputs/final_plots/` as the main figure package. `outputs/latest/` and `outputs/deliverables/manifests/` are metadata-only support folders.

No new entries were moved on the latest run; existing local archive contents are summarized below.

## Local Archive Summary

| archive_area | file_count |
| --- | --- |
| outdated deliverables docs | 6 |
| old final plot archives | 112 |
| old latest subfolders | 85 |
| old deliverables subfolders | 160 |

Visible-structure audit rows: 12. Stale reference hits: 0.

Test status: `python -m pytest -q` exit code 0; 11 passed in 1.46s

## Recommended Git Commands

```bash
git add README.md AGENTS.md .gitignore .gitattributes pytest.ini
git add src scripts tests/core docs outputs/final_plots outputs/latest/README_LATEST.md outputs/latest/manifests outputs/deliverables/manifests
git status --short --ignored
git commit -m "Polish GitHub documentation and slim output structure"
git push
```
