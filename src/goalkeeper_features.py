from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


GOALKEEPER_METADATA_COLUMNS = ["player", "team", "competition", "season", "source", "minutes"]

AVAILABLE_FEATURE_SPECS = {
    "matches": ("matches", "Reliability", "Wyscout appearances"),
    "passes": ("passes", "Distribution", "Wyscout pass count"),
    "completed_passes": ("completed_passes", "Distribution", "Wyscout accurate pass count"),
    "long_passes": ("long_passes", "Distribution", "Wyscout long pass count"),
    "pass_completion": ("pass_completion", "Distribution", "Derived accurate_passes / passes"),
    "long_pass_share": ("long_pass_share", "Distribution", "Derived long_passes / passes"),
    "passes_per90": ("passes_per90", "Distribution", "Wyscout per-90 pass rate"),
    "completed_passes_per90": ("completed_passes_per90", "Distribution", "Wyscout per-90 accurate pass rate"),
    "long_passes_per90": ("long_passes_per90", "Distribution", "Wyscout per-90 long pass rate"),
    "interceptions_per90": ("interceptions_per90", "Sweeper/active GK", "Wyscout per-90 interceptions"),
    "clearances_per90": ("clearances_per90", "Sweeper/active GK", "Wyscout per-90 clearances"),
    "defensive_activity_per90": ("defensive_activity_per90", "Sweeper/active GK", "Derived interceptions + clearances + duels per 90"),
    "duels_per90": ("duels_per90", "Box command/proxy", "Wyscout per-90 duels"),
    "duel_success_rate": ("duel_success_rate", "Box command/proxy", "Derived duels_won / duels"),
}

UNAVAILABLE_FEATURES = {
    "shots_against": "Not available in current processed Wyscout player feature table.",
    "saves": "Not available in current processed Wyscout player feature table.",
    "save_percentage": "Not available in current processed Wyscout player feature table.",
    "goals_against": "Not available at player level in current processed Wyscout feature table.",
    "clean_sheets": "Not available at player level in current processed Wyscout feature table.",
    "defensive_actions_outside_area": "Not available in current processed Wyscout event features.",
    "crosses_stopped_or_claimed": "Not available in current processed Wyscout event features.",
    "aerial_actions": "Only generic duels are available, not goalkeeper-specific aerial claims.",
}


def build_goalkeeper_features_from_wyscout(wyscout_players: pd.DataFrame, min_minutes: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"role_name", "minutes", "shortName", "team_name", "competition"}
    missing = sorted(required - set(wyscout_players.columns))
    if missing:
        raise ValueError(f"Wyscout player feature table missing required columns: {missing}")

    keep = wyscout_players["role_name"].fillna("").astype(str).str.contains("goalkeeper", case=False, na=False)
    gk = wyscout_players[keep].copy()
    gk["minutes"] = clean_numeric(gk["minutes"])
    gk = gk[gk["minutes"] >= min_minutes].copy()
    if gk.empty:
        raise ValueError("No goalkeeper rows available in Wyscout player feature table.")

    result = pd.DataFrame(index=gk.index)
    result["player"] = gk.get("shortName", gk.get("fullName", ""))
    result["team"] = gk.get("team_name", "")
    result["competition"] = gk.get("competition", "")
    result["league"] = gk.get("competition", "")
    result["season"] = "wyscout_public"
    result["source"] = "Wyscout public all-competition player features"
    result["player_id"] = gk.get("player_id", gk.get("wyId", pd.NA))
    result["team_id"] = gk.get("team_id", pd.NA)
    result["minutes"] = gk["minutes"]
    result["matches"] = clean_numeric(gk.get("appearances", np.nan))
    result["starts"] = np.nan

    result["passes"] = clean_numeric(gk.get("passes", np.nan))
    result["completed_passes"] = clean_numeric(gk.get("accurate_passes", np.nan))
    result["long_passes"] = clean_numeric(gk.get("long_passes", np.nan))
    result["pass_completion"] = safe_ratio(result["completed_passes"], result["passes"])
    result["long_pass_share"] = safe_ratio(result["long_passes"], result["passes"])
    result["passes_per90"] = per90(result["passes"], result["minutes"])
    result["completed_passes_per90"] = per90(result["completed_passes"], result["minutes"])
    result["long_passes_per90"] = per90(result["long_passes"], result["minutes"])

    interceptions = clean_numeric(gk.get("interceptions", np.nan))
    clearances = clean_numeric(gk.get("clearances", np.nan))
    duels = clean_numeric(gk.get("duels", np.nan))
    duels_won = clean_numeric(gk.get("duels_won", np.nan))
    result["interceptions_per90"] = per90(interceptions, result["minutes"])
    result["clearances_per90"] = per90(clearances, result["minutes"])
    result["duels_per90"] = per90(duels, result["minutes"])
    result["duel_success_rate"] = safe_ratio(duels_won, duels)
    result["defensive_activity_per90"] = per90(interceptions.fillna(0) + clearances.fillna(0) + duels.fillna(0), result["minutes"])

    result["height"] = clean_numeric(gk.get("height", np.nan))
    result["weight"] = clean_numeric(gk.get("weight", np.nan))
    result["foot"] = gk.get("foot", "unknown")
    result["age"] = clean_numeric(gk.get("age_at_competition_midpoint", np.nan))
    result = result.sort_values(["competition", "team", "player"]).reset_index(drop=True)

    availability = build_goalkeeper_feature_availability(result)
    validate_goalkeeper_features(result)
    return result, availability


def build_goalkeeper_feature_availability(gk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for display_name, (column, group, source_note) in AVAILABLE_FEATURE_SPECS.items():
        available = column in gk.columns and pd.to_numeric(gk[column], errors="coerce").notna().any()
        rows.append(
            {
                "feature": display_name,
                "column": column,
                "feature_group": group,
                "available": bool(available),
                "source": source_note,
                "missing_reason": "" if available else "Column is unavailable or fully missing.",
            }
        )
    for feature, reason in UNAVAILABLE_FEATURES.items():
        rows.append(
            {
                "feature": feature,
                "column": "",
                "feature_group": infer_unavailable_group(feature),
                "available": False,
                "source": "",
                "missing_reason": reason,
            }
        )
    return pd.DataFrame(rows)


def build_goalkeeper_feature_summary(gk: pd.DataFrame) -> pd.DataFrame:
    numeric_features = goalkeeper_numeric_feature_columns(gk)
    return pd.DataFrame(
        [
            {"metric": "goalkeeper_rows", "value": len(gk), "notes": "All goalkeeper team-competition rows"},
            {"metric": "unique_goalkeepers", "value": int(gk["player_id"].nunique()), "notes": "Unique Wyscout player ids"},
            {"metric": "competitions", "value": ", ".join(sorted(gk["competition"].dropna().astype(str).unique())), "notes": "Wyscout competitions"},
            {"metric": "numeric_feature_columns", "value": len(numeric_features), "notes": ", ".join(numeric_features)},
            {"metric": "data_source", "value": "Wyscout public", "notes": "FBref keeper-specific processed stats were not available in the current table"},
        ]
    )


def build_goalkeeper_missingness(gk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in gk.columns:
        rows.append(
            {
                "column": column,
                "missing_count": int(gk[column].isna().sum()),
                "missing_pct": round(float(gk[column].isna().mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def goalkeeper_numeric_feature_columns(gk: pd.DataFrame) -> list[str]:
    excluded = {"player_id", "team_id", "minutes", "matches", "starts", "height", "weight", "age"}
    candidates = []
    for column in gk.columns:
        if column in excluded:
            continue
        if column in GOALKEEPER_METADATA_COLUMNS or column in {"league", "player", "team", "competition", "source", "foot"}:
            continue
        values = pd.to_numeric(gk[column], errors="coerce")
        if values.notna().any() and values.nunique(dropna=True) > 1:
            candidates.append(column)
    return candidates


def validate_goalkeeper_features(gk: pd.DataFrame) -> None:
    if gk.empty:
        raise ValueError("Goalkeeper feature table has no rows.")
    required = {"player", "team", "competition", "season", "source", "minutes"}
    missing = sorted(required - set(gk.columns))
    if missing:
        raise ValueError(f"Goalkeeper feature table missing required columns: {missing}")
    numeric_features = goalkeeper_numeric_feature_columns(gk)
    for column in numeric_features + ["minutes"]:
        values = pd.to_numeric(gk[column], errors="coerce")
        if np.isinf(values.dropna()).any():
            raise ValueError(f"Goalkeeper feature column contains infinite values: {column}")


def clean_numeric(values: object) -> pd.Series:
    if isinstance(values, pd.Series):
        series = values
    else:
        series = pd.Series(values)
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")


def per90(values: pd.Series, minutes: pd.Series) -> pd.Series:
    values = clean_numeric(values)
    minutes = clean_numeric(minutes)
    return np.where(minutes > 0, values / minutes * 90.0, np.nan)


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = clean_numeric(numerator)
    denominator = clean_numeric(denominator)
    return np.where(denominator > 0, numerator / denominator, np.nan)


def infer_unavailable_group(feature: str) -> str:
    if feature in {"shots_against", "saves", "save_percentage", "goals_against", "clean_sheets"}:
        return "Shot stopping"
    if "cross" in feature or "aerial" in feature:
        return "Box command"
    return "Sweeper/active GK"


def load_wyscout_goalkeeper_source(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing Wyscout player feature table: {path}")
    return pd.read_csv(path)
