import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import (  # noqa: E402
    AUDIT_TABLES_DIR,
    audit_dataframe_quality,
    prepare_full_pipeline_audit_dirs,
    read_csv_if_exists,
    relative,
    write_audit_doc,
)


DATASETS = [
    ("wyscout_final_archetypes", "data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv", ["row_key"]),
    ("wyscout_team_success", "data/processed/wyscout/team_success_wyscout.csv", ["competition", "team_id"]),
    ("wyscout_team_composition", "data/processed/wyscout/team_archetype_composition_wyscout.csv", ["competition", "team_id"]),
    ("goalkeeper_archetypes", "data/processed/goalkeepers/goalkeeper_archetypes.csv", ["row_key"]),
    ("fbref_player_seasons", "data/processed/fbref/player_season_features_fbref_big5.csv", ["league", "season", "team", "player"]),
    ("current_recent_players", "data/external/current_players/current_player_features.csv", ["player", "team", "league", "season"]),
    ("current_player_matches", "data/processed/current_players/current_players_archetype_matches.csv", ["player", "team", "league", "season"]),
    ("action_value_player_features", "data/processed/action_value/player_action_value_features.csv", ["row_key"]),
    ("valued_actions", "data/processed/action_value/wyscout_valued_actions.csv", []),
    ("counterfactual_recommendations", "outputs/counterfactual_team_building/tables/team_player_recommendations_historical.csv", []),
    ("counterfactual_v2_confidence", "outputs/counterfactual_team_building_v2/tables/recommendation_confidence_v2.csv", []),
]


def main() -> None:
    prepare_full_pipeline_audit_dirs()
    summaries = []
    missingness_tables = []
    outlier_tables = []
    for dataset, rel_path, keys in DATASETS:
        path = PROJECT_ROOT / rel_path
        if not path.exists():
            summaries.append(
                {
                    "dataset": dataset,
                    "path": rel_path,
                    "exists": False,
                    "rows": 0,
                    "columns": 0,
                    "missing_cells": 0,
                    "missing_pct": 0,
                    "duplicate_key_rows": "",
                    "negative_numeric_cells": "",
                    "negative_minutes_rows": "",
                    "impossible_percentage_cells": "",
                    "forbidden_column_count": "",
                    "forbidden_columns": "",
                }
            )
            continue
        df = read_csv_if_exists(path)
        summary, missingness, outliers = audit_dataframe_quality(dataset, df, keys)
        summary["path"] = rel_path
        summary["exists"] = True
        summaries.append(summary)
        missingness_tables.append(missingness.head(30))
        if not outliers.empty:
            outlier_tables.append(outliers)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(AUDIT_TABLES_DIR / "full_data_quality_summary.csv", index=False)
    missingness_df = pd.concat(missingness_tables, ignore_index=True) if missingness_tables else pd.DataFrame(columns=["dataset", "column", "missing_pct"])
    missingness_df.to_csv(AUDIT_TABLES_DIR / "full_data_missingness_summary.csv", index=False)
    outliers_df = pd.concat(outlier_tables, ignore_index=True) if outlier_tables else pd.DataFrame(columns=["dataset", "issue", "column", "count"])
    outliers_df.to_csv(AUDIT_TABLES_DIR / "full_data_outlier_flags.csv", index=False)

    doc = "# Full Data Quality Audit\n\n"
    doc += "Major raw/processed/project-output datasets were checked for row counts, missingness, duplicate keys, negative/impossible values, per90 outliers, leakage-like betting/odds columns, and low-minute artefact risks.\n\n"
    doc += "## Dataset Summary\n\n"
    display = summary_df[["dataset", "exists", "rows", "columns", "missing_pct", "duplicate_key_rows", "forbidden_column_count"]].copy()
    doc += display.to_markdown(index=False)
    doc += "\n\n## Notable Outlier Flags\n\n"
    doc += outliers_df.head(25).to_markdown(index=False) if not outliers_df.empty else "_No outlier flags were raised._"
    write_audit_doc("FULL_DATA_QUALITY_AUDIT.md", doc)
    print(f"Data quality datasets audited: {len(summary_df)}; outlier flags: {len(outliers_df)}")


if __name__ == "__main__":
    main()
