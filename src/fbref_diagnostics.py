from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.fbref_loader import (
    METADATA_COLUMNS,
    PLAYER_STAT_TYPES,
    SOCCERDATA_NATIVE_PLAYER_STAT_TYPES,
    flatten_fbref_columns,
    make_fbref_reader,
    read_player_stat_table,
)


def diagnose_stat_type_scope(
    scope_name: str,
    leagues: str | list[str],
    seasons: list[str],
    cache_dir: Path,
    stat_types: list[str] | None = None,
    force: bool = False,
) -> pd.DataFrame:
    stat_types = stat_types or PLAYER_STAT_TYPES
    rows = []
    for stat_type in stat_types:
        rows.append(
            diagnose_one_stat_type(
                scope_name=scope_name,
                leagues=leagues,
                seasons=seasons,
                cache_dir=cache_dir,
                stat_type=stat_type,
                force=force,
            )
        )
    return pd.DataFrame(rows)


def diagnose_one_stat_type(
    scope_name: str,
    leagues: str | list[str],
    seasons: list[str],
    cache_dir: Path,
    stat_type: str,
    force: bool = False,
) -> dict:
    base = {
        "scope": scope_name,
        "leagues": ", ".join(leagues) if isinstance(leagues, list) else leagues,
        "seasons": ", ".join(seasons),
        "stat_type": stat_type,
        "soccerdata_native_supported": stat_type in SOCCERDATA_NATIVE_PLAYER_STAT_TYPES,
        "loader_path": "soccerdata_native"
        if stat_type in SOCCERDATA_NATIVE_PLAYER_STAT_TYPES
        else "manual_fbref_fallback",
    }
    try:
        reader = make_fbref_reader(seasons, cache_dir, force=force, leagues=leagues)
        raw = read_player_stat_table(reader, stat_type)
        return base | dataframe_diagnostic(raw, success=True)
    except Exception as exc:
        return base | {
            "success": False,
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "rows": 0,
            "columns": 0,
            "index_names": "",
            "first_30_flattened_columns": "",
            "has_duplicate_columns": False,
            "has_multiindex_columns": False,
            "data_columns": 0,
            "non_empty_data_columns": 0,
            "median_non_null_pct": 0.0,
            "first_blank_data_columns": "",
        }


def dataframe_diagnostic(df: pd.DataFrame, success: bool = True) -> dict:
    flattened = flatten_fbref_columns(df)
    data_columns = [
        column
        for column in flattened.columns
        if str(column).lower() not in set(METADATA_COLUMNS)
    ]
    if data_columns:
        numeric = flattened[data_columns].apply(pd.to_numeric, errors="coerce")
        non_null_counts = numeric.notna().sum()
        non_null_pct = non_null_counts / max(len(flattened), 1) * 100
        non_empty = int((non_null_counts > 0).sum())
        blank_columns = [
            str(column)
            for column, count in non_null_counts.items()
            if int(count) == 0
        ][:20]
        median_non_null_pct = float(non_null_pct.median())
    else:
        non_empty = 0
        blank_columns = []
        median_non_null_pct = 0.0
    return {
        "success": success,
        "exception_type": "",
        "exception_message": "",
        "rows": len(df),
        "columns": df.shape[1],
        "index_names": ", ".join(str(name) for name in df.index.names if name is not None),
        "first_30_flattened_columns": ", ".join(list(flattened.columns[:30])),
        "has_duplicate_columns": bool(pd.Index(df.columns).duplicated().any()),
        "has_multiindex_columns": isinstance(df.columns, pd.MultiIndex),
        "data_columns": len(data_columns),
        "non_empty_data_columns": non_empty,
        "median_non_null_pct": round(median_non_null_pct, 2),
        "first_blank_data_columns": ", ".join(blank_columns),
    }
