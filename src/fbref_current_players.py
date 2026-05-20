from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


PREFERRED_SEASONS = ["2526", "2025-26", "2025", "2425", "2024-25", "2024"]
RECENT_NOT_CURRENT_SEASONS = {"2425", "2024-25", "2024"}

REQUIRED_OUTPUT_COLUMNS = [
    "player",
    "team",
    "league",
    "season",
    "position",
    "age",
    "height",
    "weight",
    "foot",
    "minutes",
]

OPTIONAL_FBREF_MAPPINGS: dict[str, list[str]] = {
    "goals": ["standard_performance_gls", "shooting_standard_gls"],
    "assists": ["standard_performance_ast", "passing_ast"],
    "xg": ["standard_expected_xg", "shooting_expected_xg"],
    "xa": ["passing_expected_xa", "standard_expected_xa"],
    "xag": ["passing_a_xag", "standard_expected_xag"],
    "shots": ["shooting_standard_sh"],
    "passes": ["passing_total_att", "passing_types_att"],
    "pass_completion": ["passing_total_cmppct"],
    "progressive_passes": ["passing_prgp", "passing_progression_prgp", "passing_total_prgdist", "passing_n_1_per_3"],
    "carries": ["possession_carries_carries"],
    "progressive_carries": ["possession_carries_prgc", "possession_carries_1_per_3", "possession_carries_prgdist"],
    "tackles": ["defense_tackles_tkl"],
    "interceptions": ["defense_int", "misc_performance_int"],
    "blocks": ["defense_blocks_blocks"],
    "clearances": ["defense_clr"],
    "aerials_won": ["misc_aerial_duels_won", "standard_misc_aerials_won"],
    "aerials_lost": ["misc_aerial_duels_lost", "standard_misc_aerials_lost"],
    "shot_creating_actions": ["gca_sca_sca"],
    "crosses": ["passing_types_pass_types_crs", "misc_performance_crs"],
    "take_ons": ["possession_take_ons_att"],
    "successful_take_ons": ["possession_take_ons_succ"],
}

DERIVED_OUTPUT_COLUMNS = [
    "source",
    "source_url",
    "source_season_status",
    "source_notes",
]


def select_recent_fbref_season(seasons: list[object] | pd.Series) -> str:
    normalized = [normalize_season_label(season) for season in seasons if pd.notna(season)]
    unique = sorted(set(normalized), key=season_sort_key)
    if not unique:
        raise ValueError("No FBref seasons are available.")
    for preferred in PREFERRED_SEASONS:
        normalized_preferred = normalize_season_label(preferred)
        if normalized_preferred in unique:
            return normalized_preferred
    raise ValueError("FBref data does not include 2025-26 or 2024-25 season labels.")


def normalize_season_label(value: object) -> str:
    text = str(value).strip()
    if re.fullmatch(r"\d{4}", text):
        return text
    if re.fullmatch(r"\d{2}-\d{2}", text):
        return text.replace("-", "")
    if re.fullmatch(r"\d{4}-\d{2}", text):
        return text[2:4] + text[-2:]
    if re.fullmatch(r"\d{4}-\d{4}", text):
        return text[2:4] + text[-2:]
    return text


def season_sort_key(season: str) -> tuple[int, str]:
    digits = re.sub(r"\D", "", str(season))
    if len(digits) >= 4:
        return (int(digits[-2:]), str(season))
    if len(digits) >= 2:
        return (int(digits[-2:]), str(season))
    return (-1, str(season))


def is_recent_not_current(season: str) -> bool:
    return normalize_season_label(season) in RECENT_NOT_CURRENT_SEASONS


def convert_fbref_to_current_player_input(
    fbref: pd.DataFrame,
    selected_season: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    if "season" not in fbref.columns:
        raise ValueError("FBref table is missing `season`.")
    work = fbref.copy()
    work["_normalized_season"] = work["season"].apply(normalize_season_label)
    season = selected_season or select_recent_fbref_season(work["_normalized_season"])
    selected = work[work["_normalized_season"] == normalize_season_label(season)].copy()
    if selected.empty:
        raise ValueError(f"No FBref rows found for selected season {season}.")

    output = pd.DataFrame(index=selected.index)
    output["player"] = selected.get("player", "")
    output["team"] = selected.get("team", "")
    output["league"] = selected.get("league", "")
    output["season"] = selected["_normalized_season"]
    output["position"] = selected.get("pos", "")
    output["age"] = clean_numeric(selected.get("age", np.nan))
    output["height"] = np.nan
    output["weight"] = np.nan
    output["foot"] = "unknown"
    output["minutes"] = clean_numeric(coalesce_columns(selected, ["minutes", "standard_playing_time_min", "playing_time_min"]))

    mapping_rows = []
    for required in REQUIRED_OUTPUT_COLUMNS:
        if required in {"height", "weight", "foot"}:
            mapping_rows.append(mapping_row("", required, "yes", "required metadata column retained but not available from FBref; value left missing/unknown"))
        elif required == "position":
            mapping_rows.append(mapping_row("pos", required, "yes", "required metadata mapped from FBref position"))
        else:
            mapping_rows.append(mapping_row(required if required in selected.columns else "", required, "yes", "required metadata mapped from FBref when available"))

    for output_column, candidates in OPTIONAL_FBREF_MAPPINGS.items():
        source_column = first_existing_numeric_column(selected, candidates)
        if source_column:
            output[output_column] = clean_numeric(selected[source_column])
            mapping_rows.append(mapping_row(source_column, output_column, "yes", "mapped from FBref processed feature"))
        else:
            output[output_column] = np.nan
            mapping_rows.append(mapping_row("", output_column, "no", "no usable FBref processed column found"))

    output["source"] = "FBref processed Big 5 player-season table"
    output["source_url"] = "https://fbref.com/"
    output["source_season_status"] = "recent_not_current" if is_recent_not_current(season) else "current_or_latest_available"
    output["source_notes"] = (
        "Generated from existing processed FBref data; height, weight, and foot are not available in this source."
    )

    output = output[REQUIRED_OUTPUT_COLUMNS + list(OPTIONAL_FBREF_MAPPINGS) + DERIVED_OUTPUT_COLUMNS]
    output = output.dropna(subset=["player", "team", "league", "season", "minutes"], how="any")
    output = output[pd.to_numeric(output["minutes"], errors="coerce").fillna(0) > 0].copy()
    output = output.sort_values(["league", "team", "player"]).reset_index(drop=True)

    summary = {
        "selected_season": season,
        "season_status": "recent_not_current" if is_recent_not_current(season) else "current_or_latest_available",
        "available_seasons": ", ".join(sorted(set(work["_normalized_season"]), key=season_sort_key)),
        "available_leagues": ", ".join(sorted(selected["league"].dropna().astype(str).unique())),
        "rows_selected": int(len(output)),
        "unique_players_selected": int(output["player"].nunique()),
        "missing_metadata_fields": "height, weight, foot",
    }
    return output, pd.DataFrame(mapping_rows), summary


def load_fbref_processed(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing FBref processed player-season table: {path}")
    return pd.read_csv(path)


def coalesce_columns(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    result = pd.Series(np.nan, index=df.index)
    for column in columns:
        if column not in df.columns:
            continue
        values = clean_numeric(df[column])
        result = result.where(result.notna(), values)
    return result


def clean_numeric(values: object) -> pd.Series:
    if isinstance(values, pd.Series):
        series = values
    else:
        series = pd.Series(values)
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False),
        errors="coerce",
    )


def first_existing_numeric_column(df: pd.DataFrame, candidates: list[str]) -> str:
    for candidate in candidates:
        if candidate not in df.columns:
            continue
        if clean_numeric(df[candidate]).notna().any():
            return candidate
    return ""


def mapping_row(source: str, output: str, used: str, reason: str) -> dict[str, str]:
    return {
        "fbref_column": source,
        "current_player_column": output,
        "used_in_current_input_yes_no": used,
        "reason": reason,
    }
