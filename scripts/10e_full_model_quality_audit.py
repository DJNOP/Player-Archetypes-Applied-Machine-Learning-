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


def add_row(output_rows: list[dict[str, object]], **kwargs) -> None:
    base = {
        "branch": "",
        "objective": "",
        "input_dataset": "",
        "rows": "",
        "features": "",
        "validation_method": "",
        "key_metric": "",
        "metric_value": "",
        "main_caveats": "",
        "report_role": "",
    }
    base.update(kwargs)
    output_rows.append(base)


def main() -> None:
    prepare_full_pipeline_audit_dirs()
    rows: list[dict[str, object]] = []
    final_players = read_csv_if_exists(PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv")
    if not final_players.empty:
        add_row(
            rows,
            branch="stable_18_wyscout_archetypes",
            objective="outfield player archetype foundation",
            input_dataset="Wyscout event-derived player table",
            rows=len(final_players),
            features=35,
            validation_method="cluster review, stability/deep-dive sensitivity",
            key_metric="unique_archetypes",
            metric_value=final_players["final_manual_label"].nunique(),
            main_caveats="unsupervised labels are human interpretations",
            report_role="main_report",
        )
    gk = read_csv_if_exists(PROJECT_ROOT / "data" / "processed" / "goalkeepers" / "goalkeeper_archetypes.csv")
    if not gk.empty:
        add_row(
            rows,
            branch="goalkeeper_archetypes",
            objective="separate GK profile extension",
            input_dataset="goalkeeper distribution features",
            rows=len(gk),
            features="distribution-focused",
            validation_method="cluster summary and caveat review",
            key_metric="unique_gk_labels",
            metric_value=gk["final_gk_label"].nunique(),
            main_caveats="shot-stopping detail unavailable",
            report_role="main_report_extension",
        )
    robustness = read_csv_if_exists(PROJECT_ROOT / "outputs" / "latest" / "tables" / "team_success_robustness_model_results.csv")
    if not robustness.empty:
        ppm_logo = robustness[(robustness["target"].eq("points_per_match")) & (robustness["validation"].eq("leave_one_competition_out"))]
        best = ppm_logo[ppm_logo["model"].ne("baseline_mean")].sort_values("mae").head(1)
        if not best.empty:
            row = best.iloc[0]
            add_row(
                rows,
                branch="stable_team_success",
                objective="team composition association with success",
                input_dataset="98 domestic team-composition rows",
                rows=row["rows"],
                features=row["features"],
                validation_method="Leave-One-Competition-Out",
                key_metric="r2",
                metric_value=row["r2"],
                main_caveats="association only; small team sample",
                report_role="main_report",
            )
    rich = read_csv_if_exists(PROJECT_ROOT / "outputs" / "deep_feature_learning_v2" / "tables" / "rich_v2_team_success_sensitivity.csv")
    if not rich.empty:
        best = rich.sort_values("r2", ascending=False).head(1)
        add_row(
            rows,
            branch="rich_v2_features",
            objective="richer Wyscout feature branch",
            input_dataset="zone, possession-chain, rich features",
            rows=best.iloc[0].get("rows", ""),
            features=best.iloc[0].get("features", ""),
            validation_method=best.iloc[0].get("validation", "LOGO"),
            key_metric="r2",
            metric_value=best.iloc[0].get("r2", ""),
            main_caveats="competitive but more complex; not decisive",
            report_role="future_work_appendix",
        )
    action = read_csv_if_exists(PROJECT_ROOT / "outputs" / "action_value_validation" / "tables" / "action_value_team_success_robustness.csv")
    if not action.empty:
        best = action[action.get("target", "points_per_match").eq("points_per_match") if "target" in action.columns else action.index == action.index]
        if "r2" in best.columns:
            best = best.sort_values("r2", ascending=False).head(1)
        else:
            best = action.head(1)
        add_row(
            rows,
            branch="action_value_extension",
            objective="xT/action-value soft profile extension",
            input_dataset="valued Wyscout actions",
            rows=best.iloc[0].get("rows", ""),
            features=best.iloc[0].get("features", ""),
            validation_method=best.iloc[0].get("validation", "LOGO/null tests"),
            key_metric="r2",
            metric_value=best.iloc[0].get("r2", ""),
            main_caveats="soft profiles improve association; hard clusters overlap",
            report_role="advanced_appendix",
        )
    counter = read_csv_if_exists(PROJECT_ROOT / "outputs" / "counterfactual_team_building" / "tables" / "final_counterfactual_model_performance.csv")
    if not counter.empty:
        best = counter[(counter["target"].eq("points_per_match")) & (counter["validation"].eq("leave_one_competition_out"))].sort_values("mae").head(1)
        if not best.empty:
            add_row(
                rows,
                branch="counterfactual_team_building",
                objective="recommend profile changes from reduced team features",
                input_dataset="team composition and success",
                rows=best.iloc[0].get("rows", ""),
                features=best.iloc[0].get("features", ""),
                validation_method="LOGO + analogue support in v2",
                key_metric="r2",
                metric_value=best.iloc[0].get("r2", ""),
                main_caveats="model simulation, not causal; no market constraints",
                report_role="future_work_appendix",
            )

    audit = pd.DataFrame(rows)
    audit.to_csv(AUDIT_TABLES_DIR / "model_quality_audit.csv", index=False)
    comparison = audit[["branch", "objective", "key_metric", "metric_value", "report_role", "main_caveats"]].copy()
    comparison.to_csv(AUDIT_TABLES_DIR / "model_branch_comparison.csv", index=False)

    doc = "# Full Model Quality Audit\n\n"
    doc += "The audit separates the stable report foundation from appendix/future-work branches.\n\n"
    doc += audit.to_markdown(index=False)
    write_audit_doc("FULL_MODEL_QUALITY_AUDIT.md", doc)
    print(f"Model branches audited: {len(audit)}")


if __name__ == "__main__":
    main()
