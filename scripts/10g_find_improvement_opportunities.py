import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import (  # noqa: E402
    AUDIT_TABLES_DIR,
    prepare_full_pipeline_audit_dirs,
    read_csv_if_exists,
    write_audit_doc,
)


def opportunity_rows() -> list[dict[str, object]]:
    quality = read_csv_if_exists(AUDIT_TABLES_DIR / "full_data_quality_summary.csv")
    plot = read_csv_if_exists(AUDIT_TABLES_DIR / "final_plot_interpretability_audit.csv")
    model = read_csv_if_exists(AUDIT_TABLES_DIR / "model_quality_audit.csv")
    rows = [
        {
            "category": "reporting/plot improvements",
            "description": "Add short interpretation captions next to every final report figure.",
            "expected_impact": "medium",
            "effort": "low",
            "risk": "low",
            "should_do_before_report": True,
            "future_work": False,
            "affected_files_or_scripts": "docs/FINAL_PROJECT_SUMMARY.md; docs/PRESENTATION_OUTLINE.md",
        },
        {
            "category": "current-player matching improvements",
            "description": "Replace FBref-derived recent candidates with a documented current event-level player dataset when available.",
            "expected_impact": "high",
            "effort": "high",
            "risk": "medium",
            "should_do_before_report": False,
            "future_work": True,
            "affected_files_or_scripts": "data/external/current_players/; scripts/04d-04f",
        },
        {
            "category": "feature engineering improvements",
            "description": "Keep action-value soft profiles as an appendix and later integrate them into a future app rather than replacing hard archetypes.",
            "expected_impact": "medium",
            "effort": "medium",
            "risk": "medium",
            "should_do_before_report": False,
            "future_work": True,
            "affected_files_or_scripts": "outputs/action_value_validation/; docs/ACTION_VALUE_APPENDIX_SUMMARY.md",
        },
        {
            "category": "data improvements",
            "description": "Add shot-stopping goalkeeper data if a reliable source becomes available.",
            "expected_impact": "medium",
            "effort": "medium",
            "risk": "low",
            "should_do_before_report": False,
            "future_work": True,
            "affected_files_or_scripts": "scripts/05a_build_goalkeeper_features.py; src/goalkeeper_features.py",
        },
        {
            "category": "model validation improvements",
            "description": "Add nested CV or season-split validation if more seasons/team rows are added.",
            "expected_impact": "medium",
            "effort": "medium",
            "risk": "low",
            "should_do_before_report": False,
            "future_work": True,
            "affected_files_or_scripts": "scripts/03e_validate_team_success_robustness.py; src/team_success_robustness.py",
        },
        {
            "category": "counterfactual/future-app improvements",
            "description": "Add transfer feasibility constraints before presenting player recommendations as squad-building decisions.",
            "expected_impact": "high",
            "effort": "high",
            "risk": "medium",
            "should_do_before_report": False,
            "future_work": True,
            "affected_files_or_scripts": "scripts/09e-09n; docs/counterfactual_team_building_v2/",
        },
        {
            "category": "clustering improvements",
            "description": "Keep 30-archetype branch as future scouting-app work; do not promote it in the course report.",
            "expected_impact": "medium",
            "effort": "medium",
            "risk": "medium",
            "should_do_before_report": False,
            "future_work": True,
            "affected_files_or_scripts": "outputs/deep_dive/; outputs/deep_feature_learning_v2/",
        },
        {
            "category": "data improvements",
            "description": "Document remaining low-minute and per90 artefact caveats in the action-value appendix.",
            "expected_impact": "medium",
            "effort": "low",
            "risk": "low",
            "should_do_before_report": True,
            "future_work": False,
            "affected_files_or_scripts": "docs/ACTION_VALUE_APPENDIX_SUMMARY.md; docs/CLAIMS_AND_LIMITATIONS.md",
        },
        {
            "category": "reporting/plot improvements",
            "description": "Create a concise final-report table that separates main results from appendix experiments.",
            "expected_impact": "medium",
            "effort": "low",
            "risk": "low",
            "should_do_before_report": True,
            "future_work": False,
            "affected_files_or_scripts": "docs/FINAL_PROJECT_SUMMARY.md; outputs/final_report/tables/",
        },
        {
            "category": "feature engineering improvements",
            "description": "If commercial event data is available, rerun richer features and action value with better receiver/carry data.",
            "expected_impact": "high",
            "effort": "high",
            "risk": "medium",
            "should_do_before_report": False,
            "future_work": True,
            "affected_files_or_scripts": "src/zone_features.py; src/possession_features_v2.py; src/action_value_xt.py",
        },
    ]
    if not quality.empty and pd.to_numeric(quality.get("forbidden_column_count", pd.Series(dtype=float)), errors="coerce").fillna(0).sum() > 0:
        rows.insert(
            0,
            {
                "category": "data improvements",
                "description": "Remove forbidden betting/odds leakage columns detected in audit outputs.",
                "expected_impact": "high",
                "effort": "low",
                "risk": "low",
                "should_do_before_report": True,
                "future_work": False,
                "affected_files_or_scripts": "audit flagged dataset columns",
            },
        )
    if not plot.empty and (~plot["has_interpretation_note"]).any():
        rows.append(
            {
                "category": "reporting/plot improvements",
                "description": "Extend plot interpretation guide to cover any final figures not currently described.",
                "expected_impact": "medium",
                "effort": "low",
                "risk": "low",
                "should_do_before_report": True,
                "future_work": False,
                "affected_files_or_scripts": "docs/deep_dive_interpretation/PLOT_INTERPRETATION_GUIDE.md",
            }
        )
    return rows


def priority_score(row: pd.Series) -> int:
    value = {"low": 1, "medium": 2, "high": 3}
    return value[row["expected_impact"]] * 3 - value[row["effort"]] - value[row["risk"]] + (3 if row["should_do_before_report"] else 0)


def main() -> None:
    prepare_full_pipeline_audit_dirs()
    backlog = pd.DataFrame(opportunity_rows())
    backlog["priority_score"] = backlog.apply(priority_score, axis=1)
    backlog = backlog.sort_values(["should_do_before_report", "priority_score"], ascending=[False, False]).reset_index(drop=True)
    backlog.to_csv(AUDIT_TABLES_DIR / "improvement_backlog.csv", index=False)
    high = backlog[backlog["should_do_before_report"]].copy()
    high.to_csv(AUDIT_TABLES_DIR / "high_priority_report_improvements.csv", index=False)

    doc = "# Improvement Backlog\n\n"
    doc += "The backlog separates small report-readiness fixes from future-work modelling/data improvements.\n\n"
    doc += "## High Priority Before Report\n\n"
    doc += high.to_markdown(index=False) if not high.empty else "_No required pre-report fixes found._"
    doc += "\n\n## Full Backlog\n\n"
    doc += backlog.to_markdown(index=False)
    write_audit_doc("IMPROVEMENT_BACKLOG.md", doc)
    print(f"Backlog rows: {len(backlog)}; before-report rows: {len(high)}")


if __name__ == "__main__":
    main()
