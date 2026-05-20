from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.latest_outputs import LATEST_TABLES_DIR, append_latest_manifest, ensure_latest_dirs, manifest_row  # noqa: E402


TABLE_OUT = LATEST_TABLES_DIR / "data_lineage_table.csv"
DOC_OUT = PROJECT_ROOT / "docs" / "deliverables" / "DATA_LINEAGE_TABLE.md"


def lineage_rows() -> list[dict[str, str]]:
    return [
        {
            "stage": "Wyscout raw events",
            "input_data": "Wyscout event JSON files",
            "output_data": "Raw/intermediate event tables",
            "row_unit": "one action/event",
            "example_row": "A completed pass by Messi for Barcelona",
            "key_features": "event type, player, team, match, coordinates/tags where available",
            "model_or_algorithm_used": "none; source data",
            "caveat": "Raw events are not clustered directly.",
        },
        {
            "stage": "player feature engineering",
            "input_data": "Wyscout events plus player/team metadata",
            "output_data": "player_final_archetypes_labeled_wyscout.csv inputs",
            "row_unit": "player-team-competition/season snapshot",
            "example_row": "Lionel Messi (Barcelona, 2017/18)",
            "key_features": "per90 passing, shooting, duels, defending, ratios, activity rates",
            "model_or_algorithm_used": "pandas aggregation and normalization",
            "caveat": "Snapshots should not be collapsed into whole-career identities.",
        },
        {
            "stage": "outfield clustering",
            "input_data": "Outfield player snapshot features",
            "output_data": "18 frozen Wyscout outfield archetypes",
            "row_unit": "player snapshot",
            "example_row": "Cristiano Ronaldo (Real Madrid, 2017/18) -> Creative shooting forward",
            "key_features": "standardized event-derived player features",
            "model_or_algorithm_used": "unsupervised clustering with manual label freezing",
            "caveat": "Labels are football interpretations of clusters.",
        },
        {
            "stage": "goalkeeper clustering",
            "input_data": "Goalkeeper event/distribution features",
            "output_data": "2 goalkeeper archetypes",
            "row_unit": "goalkeeper snapshot",
            "example_row": "Distribution-focused goalkeeper profile",
            "key_features": "passes, long passing, distribution profile, minutes",
            "model_or_algorithm_used": "separate goalkeeper clustering",
            "caveat": "Public data lacks shot-stopping quality.",
        },
        {
            "stage": "team composition aggregation",
            "input_data": "Frozen player archetype labels and minutes",
            "output_data": "team_archetype_composition_wyscout.csv",
            "row_unit": "team-competition/season snapshot",
            "example_row": "Manchester City (Premier League 2017/18)",
            "key_features": "archetype minutes shares, role-group shares, diversity, concentration",
            "model_or_algorithm_used": "minutes-weighted aggregation",
            "caveat": "Composition describes squad usage, not transfer causality.",
        },
        {
            "stage": "team-success modelling",
            "input_data": "Team composition rows plus success table",
            "output_data": "team_success_robustness_model_results.csv",
            "row_unit": "team-season row",
            "example_row": "Predicted points per match for a domestic team-season",
            "key_features": "reduced grouped archetype/team-composition features",
            "model_or_algorithm_used": "baseline, Ridge/ElasticNet, Random Forest, Gradient Boosting",
            "caveat": "Association model, not causal proof.",
        },
        {
            "stage": "robustness validation",
            "input_data": "Team-success modelling outputs",
            "output_data": "robustness/null-test summaries",
            "row_unit": "model evaluation fold/result",
            "example_row": "Leave-One-Competition-Out Random Forest R2",
            "key_features": "MAE, RMSE, R2, null/shuffled target checks",
            "model_or_algorithm_used": "cross-validation and null tests",
            "caveat": "Team sample is small: 98 domestic rows for core modelling.",
        },
        {
            "stage": "squad template / formation fit",
            "input_data": "Archetype/team-composition outputs",
            "output_data": "squad template and formation role-slot diagnostics",
            "row_unit": "template row or formation row",
            "example_row": "4-3-3 role-slot fit score",
            "key_features": "target shares, role balance, role-slot coverage",
            "model_or_algorithm_used": "diagnostic rules and template aggregation",
            "caveat": "Not a coach model and not a transfer guarantee.",
        },
        {
            "stage": "StatsBomb external validation",
            "input_data": "StatsBomb Open Data event snapshots",
            "output_data": "StatsBomb-to-Wyscout archetype matches",
            "row_unit": "external player snapshot",
            "example_row": "Neymar or Bellingham StatsBomb snapshot mapped to closest Wyscout archetype",
            "key_features": "mapped event, zone, possession, and proxy features",
            "model_or_algorithm_used": "nearest prototype / feature-space assignment",
            "caveat": "External validation only; feature parity is partly proxy-derived.",
        },
        {
            "stage": "action-value extension",
            "input_data": "Wyscout events with locations",
            "output_data": "xT/action-value player and soft-profile outputs",
            "row_unit": "event, player snapshot, or team snapshot depending on table",
            "example_row": "pass xT added per90 for a player snapshot",
            "key_features": "xT added, positive/negative value, soft action-value profiles",
            "model_or_algorithm_used": "interpretable xT-style grid and aggregation",
            "caveat": "Appendix extension; promising but not the main hard-archetype method.",
        },
    ]


def main() -> None:
    ensure_latest_dirs()
    DOC_OUT.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(lineage_rows())
    table.to_csv(TABLE_OUT, index=False)
    text = "# Data Lineage Table\n\nThis table summarizes how the project data moves from raw event rows to report-ready model outputs.\n\n"
    text += table.to_markdown(index=False)
    text += "\n\nThe stable report uses the Wyscout outfield archetype pipeline as the main method. Appendix branches validate or extend it, but do not replace it.\n"
    DOC_OUT.write_text(text, encoding="utf-8")
    append_latest_manifest(
        [
            manifest_row(TABLE_OUT, TABLE_OUT, "csv", "method_table", "End-to-end data lineage table.", "No model outputs changed."),
            manifest_row(DOC_OUT, DOC_OUT, "md", "method_explanation", "Markdown version of data lineage table.", "Appendix branches are marked as validation/extension."),
        ]
    )
    print("Data lineage table created.")


if __name__ == "__main__":
    main()

