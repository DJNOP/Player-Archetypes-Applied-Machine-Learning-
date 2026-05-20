import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    FBREF_PLAYER_SEASON_FEATURES_PATH,
    FBREF_PROCESSED_DATA_DIR,
    FBREF_RAW_DIR,
    LATEST_TABLES_DIR,
)
from src.fbref_features import add_canonical_minutes  # noqa: E402
from src.fbref_loader import (  # noqa: E402
    BIG5_LEAGUE,
    DEFAULT_FBREF_SEASONS,
    PLAYER_STAT_TYPES,
    collect_column_mapping,
    make_fbref_reader,
    merge_player_stat_tables,
    read_player_stat_table,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build FBref Big 5 player-season feature table."
    )
    parser.add_argument(
        "--seasons",
        nargs="*",
        default=DEFAULT_FBREF_SEASONS,
        help="FBref seasons, e.g. 2017-18 2018-19.",
    )
    parser.add_argument("--force", action="store_true", help="Bypass soccerdata cache.")
    parser.add_argument(
        "--leagues",
        nargs="*",
        default=[BIG5_LEAGUE],
        help="FBref league names. Default uses Big 5 European Leagues Combined.",
    )
    parser.add_argument(
        "--stat-types",
        nargs="*",
        default=PLAYER_STAT_TYPES,
        help="FBref player-season stat types to try.",
    )
    parser.add_argument(
        "--small-test",
        action="store_true",
        help="Build only one recent season for quick debugging.",
    )
    parser.add_argument(
        "--min-successful-seasons",
        type=int,
        default=2,
        help="Fail if fewer seasons than this can be built.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    FBREF_PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FBREF_RAW_DIR.mkdir(parents=True, exist_ok=True)

    seasons = ["2022-23"] if args.small_test else args.seasons
    season_frames = []
    summary_rows = []
    mapping_rows = []

    for season in tqdm(seasons, desc="FBref seasons"):
        season_result, season_summary, column_mapping = build_one_season(
            season,
            leagues=args.leagues,
            stat_types=args.stat_types,
            force=args.force,
        )
        summary_rows.extend(season_summary)
        if not column_mapping.empty:
            column_mapping.insert(0, "requested_season", season)
            column_mapping.insert(1, "requested_leagues", ", ".join(args.leagues))
            mapping_rows.append(column_mapping)
        if season_result is not None:
            season_frames.append(season_result)

    build_summary = pd.DataFrame(summary_rows)
    if mapping_rows:
        pd.concat(mapping_rows, ignore_index=True).to_csv(
            LATEST_TABLES_DIR / "fbref_column_mapping.csv", index=False
        )

    if len(season_frames) < args.min_successful_seasons:
        build_summary.to_csv(LATEST_TABLES_DIR / "fbref_build_summary.csv", index=False)
        build_stat_type_success_summary(build_summary).to_csv(
            LATEST_TABLES_DIR / "fbref_stat_type_success_summary.csv", index=False
        )
        failed = build_summary[build_summary["status"] != "ok"]
        raise RuntimeError(
            f"Only {len(season_frames)} seasons were built successfully. "
            f"Need at least {args.min_successful_seasons}. Failures:\n"
            f"{failed[['season', 'stat_type', 'status', 'error']].to_string(index=False)}"
        )

    features = pd.concat(season_frames, ignore_index=True)
    if "league" in features.columns:
        # soccerdata 1.9.0 leaves the Bundesliga league label empty in the Big 5
        # combined table, while the team names clearly identify those rows.
        features["league"] = features["league"].fillna("GER-Bundesliga")
    features = add_canonical_minutes(features)
    features.to_csv(FBREF_PLAYER_SEASON_FEATURES_PATH, index=False)

    final_row = {
        "season": ", ".join(seasons),
        "leagues": ", ".join(args.leagues),
        "stat_type": "final_merged_table",
        "status": "ok",
        "rows": len(features),
        "columns": features.shape[1],
        "data_columns": count_data_columns(features),
        "non_empty_data_columns": count_non_empty_data_columns(features),
        "median_non_null_pct": median_non_null_pct(features),
        "partial_failure_count": int(build_summary.get("partial_failure_count", pd.Series(dtype=int)).sum())
        if not build_summary.empty
        else 0,
        "partial_failures": "",
        "error": "",
    }
    build_summary = pd.concat([build_summary, pd.DataFrame([final_row])], ignore_index=True)
    build_summary.to_csv(LATEST_TABLES_DIR / "fbref_build_summary.csv", index=False)
    success_summary = build_stat_type_success_summary(build_summary)
    success_summary.to_csv(
        LATEST_TABLES_DIR / "fbref_stat_type_success_summary.csv", index=False
    )

    missingness = build_missingness_table(features)
    missingness.to_csv(LATEST_TABLES_DIR / "fbref_missingness.csv", index=False)

    columns = pd.DataFrame(
        {
            "column": features.columns,
            "dtype": [str(features[column].dtype) for column in features.columns],
        }
    )
    columns.to_csv(LATEST_TABLES_DIR / "fbref_feature_columns.csv", index=False)

    print("FBref player-season feature build complete.\n")
    print(f"Requested seasons: {', '.join(seasons)}")
    print(f"Requested leagues: {', '.join(args.leagues)}")
    print(f"Requested stat types: {', '.join(args.stat_types)}")
    print(f"Successful seasons: {features['season'].nunique()}")
    print(f"Rows: {len(features)}")
    print(f"Unique players: {features['player'].nunique() if 'player' in features.columns else 'unknown'}")
    print(f"Leagues: {features['league'].nunique() if 'league' in features.columns else 'unknown'}")
    print(f"Saved: {FBREF_PLAYER_SEASON_FEATURES_PATH}")
    print(f"Latest tables: {LATEST_TABLES_DIR}")


def build_one_season(
    season: str,
    leagues: list[str],
    stat_types: list[str],
    force: bool,
) -> tuple[pd.DataFrame | None, list[dict], pd.DataFrame]:
    summary_rows = []
    tables = {}
    try:
        reader = make_fbref_reader([season], FBREF_RAW_DIR, force=force, leagues=leagues)
    except Exception as exc:
        return None, [
            {
                "season": season,
                "leagues": ", ".join(leagues),
                "stat_type": "reader",
                "status": "failed",
                "rows": 0,
                "columns": 0,
                "data_columns": 0,
                "non_empty_data_columns": 0,
                "median_non_null_pct": 0.0,
                "partial_failure_count": 0,
                "partial_failures": "",
                "error": str(exc),
            }
        ], pd.DataFrame()

    for stat_type in stat_types:
        try:
            table = read_player_stat_table(reader, stat_type)
            tables[stat_type] = table
            partial_failures = table.attrs.get("partial_failures", [])
            summary_rows.append(
                {
                    "season": season,
                    "leagues": ", ".join(leagues),
                    "stat_type": stat_type,
                    "status": "ok",
                    "rows": len(table),
                    "columns": table.shape[1],
                    "data_columns": count_data_columns(table),
                    "non_empty_data_columns": count_non_empty_data_columns(table),
                    "median_non_null_pct": median_non_null_pct(table),
                    "partial_failure_count": len(partial_failures),
                    "partial_failures": " || ".join(partial_failures),
                    "error": "",
                }
            )
        except Exception as exc:
            summary_rows.append(
                {
                    "season": season,
                    "leagues": ", ".join(leagues),
                    "stat_type": stat_type,
                    "status": "failed",
                    "rows": 0,
                    "columns": 0,
                    "data_columns": 0,
                    "non_empty_data_columns": 0,
                    "median_non_null_pct": 0.0,
                    "partial_failure_count": 0,
                    "partial_failures": "",
                    "error": str(exc),
                }
            )

    if "standard" not in tables:
        return None, summary_rows, collect_column_mapping(tables)

    if len(tables) < 4:
        summary_rows.append(
            {
                "season": season,
                "leagues": ", ".join(leagues),
                "stat_type": "season_merge",
                "status": "failed",
                "rows": 0,
                "columns": 0,
                "data_columns": 0,
                "non_empty_data_columns": 0,
                "median_non_null_pct": 0.0,
                "partial_failure_count": 0,
                "partial_failures": "",
                "error": "Fewer than four stat tables loaded; skipping season.",
            }
        )
        return None, summary_rows, collect_column_mapping(tables)

    try:
        merged = merge_player_stat_tables(tables)
    except Exception as exc:
        summary_rows.append(
            {
                "season": season,
                "leagues": ", ".join(leagues),
                "stat_type": "season_merge",
                "status": "failed",
                "rows": 0,
                "columns": 0,
                "data_columns": 0,
                "non_empty_data_columns": 0,
                "median_non_null_pct": 0.0,
                "partial_failure_count": 0,
                "partial_failures": "",
                "error": str(exc),
            }
        )
        return None, summary_rows, collect_column_mapping(tables)

    summary_rows.append(
        {
            "season": season,
            "leagues": ", ".join(leagues),
            "stat_type": "season_merge",
            "status": "ok",
            "rows": len(merged),
            "columns": merged.shape[1],
            "data_columns": count_data_columns(merged),
            "non_empty_data_columns": count_non_empty_data_columns(merged),
            "median_non_null_pct": median_non_null_pct(merged),
            "partial_failure_count": 0,
            "partial_failures": "",
            "error": "",
        }
    )
    return merged, summary_rows, collect_column_mapping(tables)


def build_missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in df.columns:
        missing = int(df[column].isna().sum())
        rows.append(
            {
                "column": column,
                "missing_count": missing,
                "missing_pct": round(missing / len(df) * 100, 2),
                "unique_non_missing": int(df[column].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_pct", "column"], ascending=[False, True])


def build_stat_type_success_summary(build_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stat_type, group in build_summary.groupby("stat_type"):
        ok = group[group["status"] == "ok"]
        failed = group[group["status"] != "ok"]
        rows.append(
            {
                "stat_type": stat_type,
                "successful_scopes": len(ok),
                "failed_scopes": len(failed),
                "total_rows_loaded": int(pd.to_numeric(ok["rows"], errors="coerce").fillna(0).sum()),
                "max_columns": int(pd.to_numeric(ok["columns"], errors="coerce").fillna(0).max()) if not ok.empty else 0,
                "max_data_columns": int(_numeric_column(ok, "data_columns").max()) if not ok.empty else 0,
                "max_non_empty_data_columns": int(_numeric_column(ok, "non_empty_data_columns").max()) if not ok.empty else 0,
                "median_non_null_pct": round(float(_numeric_column(ok, "median_non_null_pct").median()), 2) if not ok.empty else 0.0,
                "partial_failure_count": int(_numeric_column(group, "partial_failure_count").sum()),
                "example_failure": failed["error"].iloc[0] if not failed.empty else "",
            }
        )
    return pd.DataFrame(rows).sort_values("stat_type")


def count_data_columns(df: pd.DataFrame) -> int:
    return len([column for column in df.columns if column not in ["league", "season", "team", "player", "nation", "pos", "age", "born"]])


def count_non_empty_data_columns(df: pd.DataFrame) -> int:
    data_columns = [column for column in df.columns if column not in ["league", "season", "team", "player", "nation", "pos", "age", "born"]]
    if not data_columns:
        return 0
    numeric = df[data_columns].apply(pd.to_numeric, errors="coerce")
    return int((numeric.notna().sum() > 0).sum())


def median_non_null_pct(df: pd.DataFrame) -> float:
    data_columns = [column for column in df.columns if column not in ["league", "season", "team", "player", "nation", "pos", "age", "born"]]
    if not data_columns:
        return 0.0
    numeric = df[data_columns].apply(pd.to_numeric, errors="coerce")
    non_null_pct = numeric.notna().sum() / max(len(df), 1) * 100
    return round(float(non_null_pct.median()), 2)


def _numeric_column(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(0, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(0)


if __name__ == "__main__":
    main()
