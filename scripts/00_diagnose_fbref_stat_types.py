import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, FBREF_RAW_DIR, LATEST_TABLES_DIR  # noqa: E402
from src.fbref_diagnostics import diagnose_stat_type_scope  # noqa: E402
from src.fbref_loader import BIG5_LEAGUE, PLAYER_STAT_TYPES  # noqa: E402


OUTPUT_PATH = LATEST_TABLES_DIR / "fbref_stat_type_diagnostic.csv"
REPORT_PATH = DOCS_DIR / "FBREF_STAT_TYPE_DIAGNOSTIC.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose FBref stat type availability.")
    parser.add_argument("--force", action="store_true", help="Bypass soccerdata cache.")
    parser.add_argument("--one-league", default="ENG-Premier League")
    parser.add_argument("--one-season", default="2022-23")
    parser.add_argument(
        "--multi-seasons",
        nargs="*",
        default=["2022-23", "2023-24"],
        help="Small multi-season diagnostic scope.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    FBREF_RAW_DIR.mkdir(parents=True, exist_ok=True)

    scopes = [
        ("one_league_one_season", args.one_league, [args.one_season]),
        ("big5_combined_one_season", BIG5_LEAGUE, [args.one_season]),
        ("big5_combined_multi_season", BIG5_LEAGUE, args.multi_seasons),
    ]

    rows = []
    for scope_name, leagues, seasons in scopes:
        diagnostic = diagnose_stat_type_scope(
            scope_name=scope_name,
            leagues=leagues,
            seasons=seasons,
            cache_dir=FBREF_RAW_DIR,
            stat_types=PLAYER_STAT_TYPES,
            force=args.force,
        )
        rows.append(diagnostic)

    result = pd.concat(rows, ignore_index=True)
    result.to_csv(OUTPUT_PATH, index=False)
    write_report(result)

    print("FBref stat-type diagnostic complete.\n")
    print(
        result[
            [
                "scope",
                "stat_type",
                "success",
                "loader_path",
                "rows",
                "columns",
                "non_empty_data_columns",
                "median_non_null_pct",
                "exception_type",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved: {OUTPUT_PATH}")
    print(f"Saved: {REPORT_PATH}")


def write_report(result: pd.DataFrame) -> None:
    success = result[result["success"] == True]  # noqa: E712
    failed = result[result["success"] == False]  # noqa: E712
    previous_reason = (
        "soccerdata 1.9.0 `FBref.read_player_season_stats` only accepts "
        "`standard`, `keeper`, `shooting`, `playing_time`, and `misc`. "
        "The project previously called unsupported stat types directly, so "
        "soccerdata raised `TypeError: Invalid argument: stat_type should be in "
        "['standard', 'keeper', 'shooting', 'playing_time', 'misc']` before any "
        "manual page parse was attempted."
    )
    scopes = (
        result[["scope", "leagues", "seasons"]]
        .drop_duplicates()
        .sort_values("scope")
    )
    sparse = result[
        (result["success"] == True)  # noqa: E712
        & (result["stat_type"].isin(["passing", "passing_types", "goal_shot_creation", "defense", "possession"]))
    ][["scope", "stat_type", "data_columns", "non_empty_data_columns", "median_non_null_pct", "first_blank_data_columns"]]
    report = f"""# FBref Stat Type Diagnostic

## Why Advanced Stat Types Failed Previously

{previous_reason}

## Diagnostic Scope

{_df_to_markdown(scopes)}

## Success Summary

{_df_to_markdown(success[['scope', 'stat_type', 'loader_path', 'rows', 'columns', 'non_empty_data_columns', 'median_non_null_pct']])}

## Failure Summary

{_df_to_markdown(failed[['scope', 'stat_type', 'loader_path', 'exception_type', 'exception_message']])}

## Advanced Value Availability

{_df_to_markdown(sparse)}

## Interpretation

If an advanced stat type succeeds through `manual_fbref_fallback`, the original loader issue was soccerdata API exposure rather than a Python merge bug. However, success only means the table structure was found. The `non_empty_data_columns` and `median_non_null_pct` fields show whether the player-level values are actually populated. In the current retrieved FBref pages, several advanced tables are structurally present but many detailed player columns are blank in the source HTML itself, so those columns should not be used for final archetype clustering without another source or a confirmed historical cache.

Full diagnostic table: `outputs/latest/tables/fbref_stat_type_diagnostic.csv`.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(format_value(row[column]) for column in columns) + " |")
    return "\n".join([header, separator] + rows)


def format_value(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("|", "/")
    return text[:500]


if __name__ == "__main__":
    main()
