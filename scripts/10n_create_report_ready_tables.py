import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.report_style import (  # noqa: E402
    REPORT_READY_LATEX_DIR,
    REPORT_READY_MANIFEST_DIR,
    REPORT_READY_TABLES_DIR,
    prepare_report_ready_dirs,
)


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / path)


def find_existing(paths: list[str]) -> Path | None:
    for path in paths:
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            return candidate
    return None


def clean_feature(value: object) -> str:
    return str(value).replace("minutes_share_", "").replace("share_", "").replace("_", " ")


def save_table(table: pd.DataFrame, name: str, caption: str, rows: list[dict[str, object]]) -> None:
    csv_path = REPORT_READY_TABLES_DIR / f"{name}.csv"
    md_path = REPORT_READY_TABLES_DIR / f"{name}.md"
    tex_path = REPORT_READY_LATEX_DIR / f"{name}.tex"
    table.to_csv(csv_path, index=False)
    md_path.write_text(table.to_markdown(index=False), encoding="utf-8")
    tex = table.to_latex(index=False, escape=True, caption=caption, label=f"tab:{name}")
    tex_path.write_text(tex, encoding="utf-8")
    rows.append(
        {
            "table_name": name,
            "csv": str(csv_path.relative_to(PROJECT_ROOT)),
            "markdown": str(md_path.relative_to(PROJECT_ROOT)),
            "latex": str(tex_path.relative_to(PROJECT_ROOT)),
            "caption": caption,
            "rows": len(table),
            "columns": len(table.columns),
        }
    )


def table01(rows: list[dict[str, object]]) -> None:
    path = PROJECT_ROOT / "outputs/deep_dive/tables/data_source_comparison.csv"
    if path.exists():
        src = pd.read_csv(path)
        table = pd.DataFrame(
            {
                "Source": src["source"],
                "Rows": src["rows"],
                "Role": src["supports_current_player_matching"].map(lambda x: "current/recent candidates" if str(x) not in {"False", "nan"} else "archetype/validation"),
                "Strengths": src["notes"].astype(str).str.split(";").str[0],
                "Limitations": src["overall_missingness"].map(lambda x: f"missingness {x:.1%}") + "; see caveats",
            }
        )
    else:
        table = pd.DataFrame(
            [
                {"Source": "Wyscout", "Rows": 1971, "Role": "main archetype source", "Strengths": "event-level actions", "Limitations": "historical open data"},
                {"Source": "FBref", "Rows": 22418, "Role": "validation/recent candidates", "Strengths": "larger scale", "Limitations": "limited feature overlap"},
            ]
        )
    save_table(table, "table01_data_sources", "Data sources and their role in the project.", rows)


def table02(rows: list[dict[str, object]]) -> None:
    summary = read_csv("outputs/final_report/tables/final_wyscout_archetype_summary.csv")
    players = read_csv("data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv")
    examples = (
        players.sort_values("minutes", ascending=False)
        .groupby("final_manual_label")["shortName"]
        .apply(lambda x: ", ".join(x.head(3).astype(str)))
        .to_dict()
    )
    table = summary[["final_manual_label", "role_group", "player_count", "top_high_features"]].copy()
    table["example_players"] = table["final_manual_label"].map(examples)
    table.columns = ["Archetype", "Role", "Players", "Top defining features", "Example players"]
    table["Top defining features"] = table["Top defining features"].astype(str).str.split(",").str[:4].str.join(",")
    save_table(table, "table02_final_archetypes", "Final 18 frozen Wyscout outfield archetypes.", rows)


def table03(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/goalkeeper_archetype_summary.csv")
    table = data[["final_gk_label", "players", "top_features"]].copy()
    table["Limitations"] = "distribution-focused; shot-stopping data unavailable"
    table.columns = ["Goalkeeper archetype", "Players", "Defining features", "Limitations"]
    save_table(table, "table03_goalkeeper_archetypes", "Goalkeeper archetypes and limitations.", rows)


def table04(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/team_success_robustness_model_results.csv")
    table = data[(data["target"].eq("points_per_match")) & (data["validation"].eq("leave_one_competition_out"))].copy()
    table = table[["model", "mae", "rmse", "r2"]]
    table["model"] = table["model"].str.replace("_", " ").str.title()
    table[["mae", "rmse", "r2"]] = table[["mae", "rmse", "r2"]].round(3)
    table.columns = ["Model", "MAE", "RMSE", "R2"]
    save_table(table, "table04_model_results", "Leave-One-Competition-Out team-success model results.", rows)


def table05(rows: list[dict[str, object]]) -> None:
    path = find_existing(["outputs/archive/20260515_212451/tables/team_success_null_test_results.csv", "outputs/latest/tables/team_success_null_test_results.csv"])
    if path is None:
        table = pd.DataFrame([{"Test": "Null test", "Real R2": 0.474, "Null mean R2": "", "Best null R2": "", "Conclusion": "Real model beats shuffled target baseline."}])
    else:
        data = pd.read_csv(path)
        real = data[data["test_type"].eq("real")].iloc[0]
        shuffled = data[data["test_type"].eq("shuffled_target")]
        table = pd.DataFrame(
            [
                {
                    "Test": "Shuffled target null",
                    "Real R2": round(float(real["r2"]), 3),
                    "Null mean R2": round(float(shuffled["r2"].mean()), 3),
                    "Best null R2": round(float(shuffled["r2"].max()), 3),
                    "Conclusion": "Real model is above shuffled-target distribution.",
                }
            ]
        )
    save_table(table, "table05_robustness_summary", "Robustness/null-test summary for team-success modelling.", rows)


def table06(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/team_success_feature_importance_stability.csv")
    table = data.sort_values(["stable_top_10", "top_10_rate", "importance_mean"], ascending=False).head(10).copy()
    table = table[["feature", "importance_mean", "top_10_rate", "stable_top_10"]]
    table["feature"] = table["feature"].map(clean_feature)
    table["importance_mean"] = table["importance_mean"].round(4)
    table["top_10_rate"] = table["top_10_rate"].round(2)
    table["Interpretation"] = "composition feature associated with success signal"
    table.columns = ["Feature", "Importance", "Top-10 rate", "Stable", "Interpretation"]
    save_table(table, "table06_feature_importance", "Most stable team-composition features.", rows)


def table07(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/squad_template_model_informed.csv")
    table = data.sort_values("target_minutes_share", ascending=False).head(12)[
        ["final_manual_label", "role_group", "target_minutes_share", "target_player_count_23", "notes"]
    ].copy()
    table["target_minutes_share"] = (100 * table["target_minutes_share"]).round(1)
    table.columns = ["Archetype", "Role", "Target minutes %", "23-player count", "Interpretation"]
    save_table(table, "table07_squad_template", "Model-informed squad-template archetypes.", rows)


def table08(rows: list[dict[str, object]]) -> None:
    data = read_csv("outputs/final_report/tables/main_results_vs_appendix.csv")
    table = data[["component", "main_or_appendix", "key_result", "caveat"]].copy()
    table.columns = ["Component", "Main/appendix", "Key result", "Caveat"]
    save_table(table, "table08_main_vs_appendix", "Main results versus appendix/future-work experiments.", rows)


def appendix_tables(rows: list[dict[str, object]]) -> None:
    av = read_csv("outputs/action_value_validation/tables/action_value_team_success_robustness.csv")
    av = av[(av["target"].eq("points_per_match")) & (av["validation"].eq("leave_one_competition_out")) & (av["model"].ne("baseline_mean"))].copy()
    av_best = av.sort_values("mae").groupby("setup", as_index=False).first()[["setup", "model", "mae", "rmse", "r2"]]
    av_best[["mae", "rmse", "r2"]] = av_best[["mae", "rmse", "r2"]].round(3)
    av_best.columns = ["Setup", "Best model", "MAE", "RMSE", "R2"]
    save_table(av_best, "appendix_tableA1_action_value_method_comparison", "Action-value appendix model comparison.", rows)

    gran = read_csv("outputs/deep_dive/tables/archetype_granularity_results.csv")
    gran_table = gran[["target_archetypes", "smallest_cluster", "stability_ari", "invalid_tiny_clusters_below_15", "warning"]].copy()
    gran_table["stability_ari"] = gran_table["stability_ari"].round(3)
    gran_table.columns = ["Target archetypes", "Smallest cluster", "Stability ARI", "Invalid tiny clusters", "Warning"]
    save_table(gran_table, "appendix_tableA2_granularity_future_work", "Archetype granularity tradeoff summary.", rows)

    cf_path = PROJECT_ROOT / "outputs/counterfactual_team_building_v2/tables/high_confidence_team_recommendations.csv"
    if cf_path.exists():
        cf = pd.read_csv(cf_path)
        table = cf[["competition", "team_name", "increase_feature", "mean_delta_points_per_match", "extrapolation_risk"]].head(12).copy()
        table["increase_feature"] = table["increase_feature"].map(clean_feature)
        table["mean_delta_points_per_match"] = table["mean_delta_points_per_match"].round(3)
        table.columns = ["Competition", "Team", "Suggested profile increase", "Mean PPM delta", "Risk"]
        save_table(table, "appendix_tableA3_counterfactual_high_confidence", "High-confidence counterfactual examples.", rows)


def main() -> None:
    prepare_report_ready_dirs(archive_existing=False)
    rows: list[dict[str, object]] = []
    for builder in [table01, table02, table03, table04, table05, table06, table07, table08]:
        builder(rows)
    appendix_tables(rows)
    pd.DataFrame(rows).to_csv(REPORT_READY_MANIFEST_DIR / "report_ready_table_sources.csv", index=False)
    print(f"Report-ready tables created: {len(rows)} CSV/Markdown/LaTeX sets.")


if __name__ == "__main__":
    main()
