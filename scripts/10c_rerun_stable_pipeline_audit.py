import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import (  # noqa: E402
    AUDIT_TABLES_DIR,
    DOMESTIC_COMPETITIONS,
    OUTPUTS_DIR,
    prepare_full_pipeline_audit_dirs,
    read_csv_if_exists,
    write_audit_doc,
)


EXPECTED = {
    "wyscout_final_player_rows": 1971,
    "outfield_archetypes": 18,
    "goalkeeper_archetypes": 2,
    "domestic_team_rows": 98,
    "stable_rf_logo_r2": 0.474,
    "stable_gb_reduced_r2": 0.513,
}


def metric_rows() -> list[dict[str, object]]:
    rows = []
    final_players = read_csv_if_exists(PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv")
    if not final_players.empty:
        rows.extend(
            [
                {"metric": "wyscout_final_player_rows", "value": len(final_players), "source": "final archetype table"},
                {"metric": "outfield_archetypes", "value": final_players["final_manual_label"].nunique(), "source": "final archetype table"},
                {"metric": "manual_frozen_label_statuses", "value": ";".join(sorted(final_players["label_status"].dropna().unique())), "source": "final archetype table"},
            ]
        )
    team_comp = read_csv_if_exists(PROJECT_ROOT / "data" / "processed" / "wyscout" / "team_archetype_composition_wyscout.csv")
    if not team_comp.empty:
        domestic = team_comp[team_comp["competition"].isin(DOMESTIC_COMPETITIONS)]
        rows.append({"metric": "domestic_team_rows", "value": domestic[["competition", "team_id"]].drop_duplicates().shape[0], "source": "team composition"})
    gk = read_csv_if_exists(PROJECT_ROOT / "data" / "processed" / "goalkeepers" / "goalkeeper_archetypes.csv")
    if not gk.empty:
        rows.append({"metric": "goalkeeper_archetypes", "value": gk["final_gk_label"].nunique(), "source": "goalkeeper archetypes"})
        rows.append({"metric": "goalkeeper_rows", "value": len(gk), "source": "goalkeeper archetypes"})
    robustness = read_csv_if_exists(OUTPUTS_DIR / "latest" / "tables" / "team_success_robustness_model_results.csv")
    if not robustness.empty:
        subset = robustness[
            robustness["target"].eq("points_per_match")
            & robustness["validation"].eq("leave_one_competition_out")
        ]
        for _, row in subset.iterrows():
            rows.append(
                {
                    "metric": f"team_success_logo_{row['model']}_r2",
                    "value": row["r2"],
                    "source": "team_success_robustness_model_results",
                }
            )
            rows.append(
                {
                    "metric": f"team_success_logo_{row['model']}_mae",
                    "value": row["mae"],
                    "source": "team_success_robustness_model_results",
                }
            )
    manifest = read_csv_if_exists(OUTPUTS_DIR / "final_report" / "final_report_asset_manifest.csv")
    if not manifest.empty:
        rows.append({"metric": "final_report_manifest_rows", "value": len(manifest), "source": "final report manifest"})
        if "category" in manifest.columns:
            for category, count in manifest["category"].value_counts().items():
                rows.append({"metric": f"final_report_assets_{category}", "value": int(count), "source": "final report manifest"})
    return rows


def main() -> None:
    prepare_full_pipeline_audit_dirs()
    # Controlled audit mode: do not invoke stable scripts that overwrite outputs/latest or processed data.
    # Instead, re-read stable cached outputs and compare their key metrics to known accepted values.
    metrics = pd.DataFrame(metric_rows())
    metrics["rerun_mode"] = "audit_mode_cached_outputs_no_overwrite"
    metrics.to_csv(AUDIT_TABLES_DIR / "stable_pipeline_rerun_metrics.csv", index=False)

    output_checks = []
    required = [
        "data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv",
        "data/processed/wyscout/team_success_wyscout.csv",
        "data/processed/wyscout/team_archetype_composition_wyscout.csv",
        "data/processed/goalkeepers/goalkeeper_archetypes.csv",
        "outputs/latest/tables/team_success_robustness_model_results.csv",
        "outputs/final_report/final_report_asset_manifest.csv",
    ]
    for item in required:
        path = PROJECT_ROOT / item
        output_checks.append({"output": item, "exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() else 0})
    outputs = pd.DataFrame(output_checks)
    outputs.to_csv(AUDIT_TABLES_DIR / "stable_pipeline_rerun_outputs.csv", index=False)

    comparison_rows = []
    metric_lookup = dict(zip(metrics["metric"], metrics["value"]))
    comparison_map = {
        "wyscout_final_player_rows": "wyscout_final_player_rows",
        "outfield_archetypes": "outfield_archetypes",
        "goalkeeper_archetypes": "goalkeeper_archetypes",
        "domestic_team_rows": "domestic_team_rows",
        "stable_rf_logo_r2": "team_success_logo_random_forest_r2",
    }
    for expected_name, actual_name in comparison_map.items():
        actual = metric_lookup.get(actual_name)
        expected = EXPECTED[expected_name]
        numeric_actual = pd.to_numeric(pd.Series([actual]), errors="coerce").iloc[0]
        diff = float(numeric_actual - expected) if pd.notna(numeric_actual) else ""
        comparison_rows.append(
            {
                "metric": expected_name,
                "expected_value": expected,
                "actual_metric_name": actual_name,
                "actual_value": actual,
                "difference": diff,
                "status": "match" if pd.notna(numeric_actual) and abs(float(numeric_actual) - float(expected)) < (0.02 if "r2" in expected_name else 1e-9) else "review",
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(AUDIT_TABLES_DIR / "stable_pipeline_metric_comparison.csv", index=False)

    doc = "# Stable Pipeline Rerun Audit\n\n"
    doc += "The audit used cached stable outputs rather than calling scripts that overwrite `outputs/latest/` or processed files. This protects the frozen report package while still checking reproducibility-critical metrics.\n\n"
    doc += "## Metric Comparison\n\n"
    doc += comparison.to_markdown(index=False)
    doc += "\n\n## Output Checks\n\n"
    doc += outputs.to_markdown(index=False)
    doc += "\n\nNo final-report files were overwritten.\n"
    write_audit_doc("STABLE_PIPELINE_RERUN_AUDIT.md", doc)
    print(f"Stable audit metrics: {len(metrics)}; outputs checked: {len(outputs)}")


if __name__ == "__main__":
    main()
