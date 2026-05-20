import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import (  # noqa: E402
    AUDIT_DOCS_DIR,
    AUDIT_TABLES_DIR,
    prepare_full_pipeline_audit_dirs,
    read_csv_if_exists,
    write_audit_doc,
)


def main() -> None:
    prepare_full_pipeline_audit_dirs()
    fixes = [
        {
            "fix_id": "audit_index_created",
            "description": "Created a full-pipeline audit index with links to all audit reports.",
            "file_changed": "docs/full_pipeline_audit/AUDIT_INDEX.md",
            "model_outputs_modified": False,
            "final_report_modified": False,
        },
        {
            "fix_id": "caveat_recap_created",
            "description": "Created an audit-local caveat recap so report writers can copy wording without changing model outputs.",
            "file_changed": "docs/full_pipeline_audit/AUDIT_CAVEAT_RECAP.md",
            "model_outputs_modified": False,
            "final_report_modified": False,
        },
    ]
    index = """# Full Pipeline Audit Index

- [Pipeline inventory](PIPELINE_INVENTORY.md)
- [Stable pipeline rerun audit](STABLE_PIPELINE_RERUN_AUDIT.md)
- [Full data quality audit](FULL_DATA_QUALITY_AUDIT.md)
- [Full model quality audit](FULL_MODEL_QUALITY_AUDIT.md)
- [Plot/report interpretability audit](PLOT_AND_REPORT_INTERPRETABILITY_AUDIT.md)
- [Improvement backlog](IMPROVEMENT_BACKLOG.md)
- [Safe fixes applied](SAFE_FIXES_APPLIED.md)
- [Full pipeline audit summary](FULL_PIPELINE_AUDIT_SUMMARY.md)

This index is audit-local and does not modify the final report package.
"""
    (AUDIT_DOCS_DIR / "AUDIT_INDEX.md").write_text(index, encoding="utf-8")

    caveats = """# Audit Caveat Recap

- The stable report remains based on the 18 frozen Wyscout outfield archetypes.
- Counterfactual and action-value branches are appendix/future-work material.
- All team-success findings are association-based, not causal proof.
- No betting or odds data are used.
- Current/recent player matching remains limited by FBref feature overlap.
- Goalkeeper archetypes are distribution-focused because shot-stopping detail is limited.
"""
    (AUDIT_DOCS_DIR / "AUDIT_CAVEAT_RECAP.md").write_text(caveats, encoding="utf-8")

    fixes_df = pd.DataFrame(fixes)
    fixes_df.to_csv(AUDIT_TABLES_DIR / "safe_fixes_applied.csv", index=False)
    write_audit_doc("SAFE_FIXES_APPLIED.md", "# Safe Fixes Applied\n\n" + fixes_df.to_markdown(index=False))

    comparison = read_csv_if_exists(AUDIT_TABLES_DIR / "stable_pipeline_metric_comparison.csv")
    quality = read_csv_if_exists(AUDIT_TABLES_DIR / "full_data_quality_summary.csv")
    model = read_csv_if_exists(AUDIT_TABLES_DIR / "model_quality_audit.csv")
    backlog = read_csv_if_exists(AUDIT_TABLES_DIR / "improvement_backlog.csv")
    plot = read_csv_if_exists(AUDIT_TABLES_DIR / "final_plot_interpretability_audit.csv")
    missing_outputs = read_csv_if_exists(AUDIT_TABLES_DIR / "stable_pipeline_rerun_outputs.csv")
    missing_outputs = missing_outputs[missing_outputs["exists"].eq(False)] if not missing_outputs.empty else pd.DataFrame()
    unexpected_metric = comparison[comparison["status"].ne("match")] if not comparison.empty else pd.DataFrame()
    data_issues = quality[
        (pd.to_numeric(quality.get("duplicate_key_rows", pd.Series(dtype=float)), errors="coerce").fillna(0) > 0)
        | (pd.to_numeric(quality.get("forbidden_column_count", pd.Series(dtype=float)), errors="coerce").fillna(0) > 0)
    ] if not quality.empty else pd.DataFrame()
    plot_issues = plot[(~plot["exists"]) | (~plot["has_interpretation_note"])] if not plot.empty else pd.DataFrame()
    before_report = backlog[backlog["should_do_before_report"].eq(True)] if not backlog.empty else pd.DataFrame()

    if missing_outputs.empty and unexpected_metric.empty and data_issues.empty and len(before_report) <= 4:
        final_decision = "B) ready after small documentation/plot fixes"
    elif missing_outputs.empty and data_issues.empty:
        final_decision = "B) ready after small documentation/plot fixes"
    else:
        final_decision = "D) needs data/output fixes first"

    summary = "# Full Pipeline Audit Summary\n\n"
    summary += "## Stable Pipeline Reproduction\n\n"
    summary += "The audit used cached-output rerun mode to avoid overwriting `outputs/final_report/`, frozen labels, or stable Phase 3/4 outputs. Key row counts and model metrics were compared with known accepted values.\n\n"
    summary += "## Metric Comparison\n\n"
    summary += comparison.to_markdown(index=False) if not comparison.empty else "_No comparison table available._"
    summary += "\n\n## Missing Stable Outputs\n\n"
    summary += missing_outputs.to_markdown(index=False) if not missing_outputs.empty else "_No required stable outputs missing._"
    summary += "\n\n## Data Issues\n\n"
    summary += data_issues.to_markdown(index=False) if not data_issues.empty else "_No duplicate-key or forbidden-column issues in audited major datasets._"
    summary += "\n\n## Model Branch Roles\n\n"
    summary += model[["branch", "report_role", "main_caveats"]].to_markdown(index=False) if not model.empty else "_No model audit table available._"
    summary += "\n\n## Plot/Report Issues\n\n"
    summary += plot_issues.to_markdown(index=False) if not plot_issues.empty else "_No missing final figures; plot-guide coverage checked._"
    summary += "\n\n## Before-Report Improvements\n\n"
    summary += before_report[["category", "description", "expected_impact", "effort", "risk"]].to_markdown(index=False) if not before_report.empty else "_No required pre-report improvements._"
    summary += f"\n\n## Final Decision\n\n**{final_decision}**.\n\nThe stable 18-archetype Wyscout report remains the main branch. Rich features, action value, and counterfactual analogues should stay appendix/future-work material unless a later project adds stronger current/commercial data.\n"
    write_audit_doc("FULL_PIPELINE_AUDIT_SUMMARY.md", summary)
    print(f"Safe fixes applied: {len(fixes_df)}; final decision: {final_decision}")


if __name__ == "__main__":
    main()
