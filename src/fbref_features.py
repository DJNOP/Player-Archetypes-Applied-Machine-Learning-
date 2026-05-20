from __future__ import annotations

import re

import numpy as np
import pandas as pd


FBREF_METADATA_TOKENS = {
    "player",
    "team",
    "squad",
    "league",
    "comp",
    "season",
    "nation",
    "country",
    "pos",
    "position",
    "born",
    "birth",
    "age",
    "url",
    "matches",
}

MINUTES_ALIASES = [
    "minutes",
    "standard_playing_time_min",
    "playing_time_playing_time_min",
    "playing_time_min",
    "min",
]

NINETIES_ALIASES = [
    "nineties",
    "standard_playing_time_90s",
    "playing_time_playing_time_90s",
    "playing_time_90s",
    "n_90s",
]


def add_canonical_minutes(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["minutes"] = coalesce_numeric(result, MINUTES_ALIASES)
    result["nineties"] = coalesce_numeric(result, NINETIES_ALIASES)
    if "nineties" in result.columns:
        result["nineties"] = result["nineties"].where(result["nineties"] > 0, result["minutes"] / 90.0)
    return result


def create_fbref_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    result = add_canonical_minutes(df)
    result = add_relevant_per90_features(result)

    result["defensive_activity"] = sum_matching_columns(
        result, ["tkl", "int", "blocks", "clr"], prefer_per90=True
    )
    result["ball_winning"] = sum_matching_columns(
        result, ["tklw", "tkl_int", "interceptions", "int"], prefer_per90=True
    )
    result["creative_activity"] = sum_matching_columns(
        result, ["sca", "kp", "xag", "xa", "ast"], prefer_per90=True
    )
    result["progression_activity"] = sum_matching_columns(
        result, ["prgp", "prgc", "prog", "progressive"], prefer_per90=True
    )
    result["possession_involvement"] = sum_matching_columns(
        result, ["touches", "passes_att", "total_att", "carries"], prefer_per90=True
    )
    result["aerial_strength"] = safe_ratio_by_matches(result, "won", "lost", include_prefix="aerial")
    result["shooting_intensity"] = first_matching_numeric(result, ["sh_90", "sh_per90", "shooting_standard_sh_90"])
    result["crossing_intensity"] = first_matching_numeric(result, ["crs_90", "crs_per90", "crosses"])

    return result


def add_relevant_per90_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    nineties = pd.to_numeric(result.get("nineties", np.nan), errors="coerce")
    if nineties.isna().all():
        return result

    tokens = [
        "cmp",
        "att",
        "prgp",
        "prgc",
        "n_1_3",
        "ppa",
        "crs",
        "sca",
        "gca",
        "kp",
        "xag",
        "xa",
        "touches",
        "carries",
        "take",
        "tkl",
        "int",
        "blocks",
        "clr",
        "err",
        "won",
        "lost",
        "fls",
        "fld",
        "crdy",
        "crdr",
    ]
    for column in list(result.columns):
        lower = str(column).lower()
        if any(
            marker in lower
            for marker in [
                "_activity",
                "_intensity",
                "_involvement",
                "_strength",
            ]
        ):
            continue
        if is_metadata_column(column) or lower.endswith("_per90") or "pct" in lower:
            continue
        if not any(token in lower for token in tokens):
            continue
        values = clean_numeric_series(result[column])
        if values.notna().sum() == 0:
            continue
        result[f"{column}_per90"] = np.where(nineties > 0, values / nineties, 0.0)
    return result


def select_fbref_clustering_features(df: pd.DataFrame) -> list[str]:
    work = create_fbref_derived_features(df)
    candidates: list[str] = []

    preferred_patterns = [
        "per90",
        "_90",
        "pct",
        "prgp",
        "prgc",
        "sca",
        "gca",
        "xg",
        "xag",
        "xa",
        "kp",
        "final_third",
        "n_1_3",
        "ppa",
        "crspa",
        "crs",
        "tkl",
        "int",
        "blocks",
        "clr",
        "aerial",
        "touches",
        "carries",
        "take",
        "att_pen",
        "progression_activity",
        "creative_activity",
        "defensive_activity",
        "ball_winning",
        "shooting_intensity",
        "crossing_intensity",
        "possession_involvement",
    ]

    for column in work.columns:
        if is_metadata_column(column):
            continue
        column_lower = column.lower()
        if any(pattern in column_lower for pattern in preferred_patterns):
            candidates.append(column)

    candidates = _drop_bad_feature_columns(work, candidates)
    if not candidates:
        raise ValueError("No usable FBref clustering features were selected.")
    return candidates


def get_fbref_feature_groups(feature_columns: list[str]) -> dict[str, list[str]]:
    groups = {
        "passing_progression": [],
        "shot_creation": [],
        "possession_carrying": [],
        "defense": [],
        "aerial_misc_discipline": [],
        "shooting": [],
    }
    for column in feature_columns:
        lower = column.lower()
        if any(token in lower for token in ["passing", "passes", "cmp", "pass", "prgp", "n_1_3", "ppa", "crs", "crossing"]):
            groups["passing_progression"].append(column)
        if any(token in lower for token in ["sca", "gca", "kp", "xag", "xa", "creative"]):
            groups["shot_creation"].append(column)
        if any(token in lower for token in ["possession", "touches", "carries", "take", "prgc"]):
            groups["possession_carrying"].append(column)
        if any(token in lower for token in ["defense", "tkl", "blocks", "clr", "ball_winning", "interception"]) or _has_interception_token(lower):
            groups["defense"].append(column)
        if any(token in lower for token in ["aerial", "won", "lost", "fls", "fld", "crdy", "crdr"]):
            groups["aerial_misc_discipline"].append(column)
        if any(token in lower for token in ["shooting", "sh_", "sot", "gls", "xg", "goals"]):
            groups["shooting"].append(column)
    return groups


def _has_interception_token(column: str) -> bool:
    return (
        column == "int"
        or column.endswith("_int")
        or "_int_" in column
        or column.endswith("_int_per90")
    )


def missing_advanced_feature_groups(feature_columns: list[str]) -> list[str]:
    groups = get_fbref_feature_groups(feature_columns)
    required = ["passing_progression", "shot_creation", "possession_carrying", "defense"]
    return [group for group in required if not groups[group]]


def prepare_fbref_clustering_data(
    df: pd.DataFrame,
    min_minutes: float = 900,
    exclude_goalkeepers: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    work = create_fbref_derived_features(df)
    if "minutes" not in work.columns:
        raise ValueError("FBref data is missing minutes.")
    work = work[pd.to_numeric(work["minutes"], errors="coerce").fillna(0) >= min_minutes].copy()
    if exclude_goalkeepers and "pos" in work.columns:
        work = work[~work["pos"].fillna("").astype(str).str.contains("GK", case=False)].copy()
    if len(work) < 100:
        raise ValueError(f"Only {len(work)} FBref rows remain after filtering.")

    work["role_group"] = work.apply(assign_fbref_role_group, axis=1)
    feature_columns = select_fbref_clustering_features(work)
    validate_no_fbref_metadata_leakage(feature_columns)
    feature_matrix = work[feature_columns].apply(clean_numeric_series, axis=0)
    feature_matrix = feature_matrix.replace([np.inf, -np.inf], np.nan)
    feature_matrix = feature_matrix.fillna(feature_matrix.median(numeric_only=True))
    feature_matrix = feature_matrix.fillna(0.0)

    return work.reset_index(drop=True), feature_matrix.reset_index(drop=True), feature_columns


def assign_fbref_role_group(row: pd.Series) -> str:
    pos = str(row.get("pos", "")).upper()
    parts = {part.strip() for part in re.split(r"[,/ ]+", pos) if part.strip()}
    if "GK" in parts:
        return "goalkeeper"
    has_def = bool(parts & {"DF", "FB", "CB", "LB", "RB", "WB"})
    has_mid = bool(parts & {"MF", "DM", "CM", "AM", "LM", "RM"})
    has_att = bool(parts & {"FW", "LW", "RW", "ST"})
    if has_def and not has_mid and not has_att:
        return "defender"
    if has_mid and not has_def and not has_att:
        return "midfielder"
    if has_att and not has_mid and not has_def:
        return "attacker"
    if has_att:
        return "attacker"
    if has_mid:
        return "midfielder"
    if has_def:
        return "defender"
    return "wide_or_mixed"


def validate_no_fbref_metadata_leakage(feature_columns: list[str]) -> None:
    leaked = [column for column in feature_columns if is_metadata_column(column)]
    if leaked:
        raise ValueError(f"Metadata columns leaked into FBref clustering features: {leaked}")


def is_metadata_column(column: object) -> bool:
    text = str(column).lower()
    if text in FBREF_METADATA_TOKENS:
        return True
    if text in {"minutes", "nineties", "min", "n_90s"}:
        return True
    if text.endswith("_n_90s") or text.endswith("_90s"):
        return True
    if "playing_time" in text and any(
        token in text
        for token in ["min", "90s", "mp", "starts", "mn_per_mp", "minpct", "on_off"]
    ):
        return True
    return any(token in text for token in ["player", "team", "league", "season", "nation", "country", "born", "birth", "url"])


def coalesce_numeric(df: pd.DataFrame, aliases: list[str]) -> pd.Series:
    for alias in aliases:
        if alias in df.columns:
            return clean_numeric_series(df[alias])
    fuzzy = []
    for column in df.columns:
        lower = str(column).lower()
        if any(alias in lower for alias in aliases):
            fuzzy.append(column)
    if fuzzy:
        return clean_numeric_series(df[fuzzy[0]])
    return pd.Series(np.nan, index=df.index)


def clean_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .replace({"nan": np.nan, "None": np.nan, "<NA>": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def first_matching_numeric(df: pd.DataFrame, patterns: list[str]) -> pd.Series:
    for pattern in patterns:
        for column in df.columns:
            if pattern in str(column).lower():
                return clean_numeric_series(df[column]).fillna(0.0)
    return pd.Series(0.0, index=df.index)


def sum_matching_columns(
    df: pd.DataFrame,
    patterns: list[str],
    prefer_per90: bool = True,
) -> pd.Series:
    matches = []
    for column in df.columns:
        lower = str(column).lower()
        if is_metadata_column(column):
            continue
        if any(pattern in lower for pattern in patterns):
            if prefer_per90 and not ("_90" in lower or "per90" in lower or lower.endswith("_pct")):
                continue
            matches.append(column)
    if not matches and prefer_per90:
        return sum_matching_columns(df, patterns, prefer_per90=False)
    if not matches:
        return pd.Series(0.0, index=df.index)
    return df[matches].apply(clean_numeric_series, axis=0).fillna(0.0).sum(axis=1)


def safe_ratio_by_matches(
    df: pd.DataFrame,
    numerator_token: str,
    denominator_token: str,
    include_prefix: str,
) -> pd.Series:
    numerator = None
    denominator = None
    for column in df.columns:
        lower = str(column).lower()
        if include_prefix in lower and numerator_token in lower:
            numerator = clean_numeric_series(df[column]).fillna(0.0)
        if include_prefix in lower and denominator_token in lower:
            denominator = clean_numeric_series(df[column]).fillna(0.0)
    if numerator is None:
        return pd.Series(0.0, index=df.index)
    if denominator is None:
        return numerator
    total = numerator + denominator
    return pd.Series(np.where(total > 0, numerator / total, 0.0), index=df.index)


def _drop_bad_feature_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    usable = []
    seen = set()
    for column in columns:
        if column in seen or column not in df.columns:
            continue
        seen.add(column)
        values = clean_numeric_series(df[column]).replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty or values.nunique() <= 1:
            continue
        usable.append(column)
    return usable
