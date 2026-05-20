from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import WYSCOUT_EXTERNAL_DIR
from src.wyscout_loader import load_matches, load_teams


DOMESTIC_COMPETITIONS = ["England", "France", "Germany", "Italy", "Spain"]
TOURNAMENT_COMPETITIONS = ["World_Cup", "European_Championship"]
ALL_TEAM_SUCCESS_COMPETITIONS = DOMESTIC_COMPETITIONS + TOURNAMENT_COMPETITIONS


def build_wyscout_team_success_table(
    competitions: list[str] | None = None,
    root: Path = WYSCOUT_EXTERNAL_DIR,
) -> pd.DataFrame:
    competitions = competitions or ALL_TEAM_SUCCESS_COMPETITIONS
    teams = load_team_lookup(root)
    frames = []
    for competition in competitions:
        matches = load_matches(competition, root=root)
        match_rows = extract_team_match_results(matches, competition)
        table = aggregate_team_success(match_rows, competition)
        table = table.merge(teams, on="team_id", how="left")
        table["team_name"] = table["team_name"].fillna(table["team_id"].astype(str))
        frames.append(table)

    result = pd.concat(frames, ignore_index=True)
    validate_team_success_table(result)
    return result.sort_values(["competition", "rank_in_competition", "team_name"]).reset_index(drop=True)


def extract_team_match_results(matches: pd.DataFrame, competition: str) -> pd.DataFrame:
    required = ["wyId", "teamsData"]
    missing = [column for column in required if column not in matches.columns]
    if missing:
        raise ValueError(f"Matches table missing columns: {missing}")

    rows = []
    for _, match in matches.iterrows():
        teams_data = ensure_dict(match["teamsData"])
        if len(teams_data) != 2:
            continue
        entries = []
        for team_key, team_data in teams_data.items():
            team_data = ensure_dict(team_data)
            team_id = int(team_data.get("teamId", team_key))
            score = safe_int(team_data.get("score"), default=0)
            score_et = safe_int(team_data.get("scoreET"), default=0)
            score_p = safe_int(team_data.get("scoreP"), default=0)
            side = str(team_data.get("side", ""))
            entries.append(
                {
                    "team_id": team_id,
                    "side": side,
                    "score": score,
                    "score_et": score_et,
                    "score_p": score_p,
                }
            )
        if len(entries) != 2:
            continue

        for idx, entry in enumerate(entries):
            opponent = entries[1 - idx]
            goals_for = entry["score"]
            goals_against = opponent["score"]
            final_for = entry["score"] + entry["score_et"]
            final_against = opponent["score"] + opponent["score_et"]
            if final_for > final_against:
                result = "win"
                points = 3
            elif final_for < final_against:
                result = "loss"
                points = 0
            else:
                result = "draw"
                points = 1

            rows.append(
                {
                    "competition": competition,
                    "match_id": int(match["wyId"]),
                    "team_id": entry["team_id"],
                    "opponent_team_id": opponent["team_id"],
                    "side": entry["side"],
                    "goals_for": goals_for,
                    "goals_against": goals_against,
                    "final_goals_for": final_for,
                    "final_goals_against": final_against,
                    "penalty_score_for": entry["score_p"],
                    "penalty_score_against": opponent["score_p"],
                    "result": result,
                    "points": points,
                    "tournament_mode": competition in TOURNAMENT_COMPETITIONS,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "competition",
                "match_id",
                "team_id",
                "opponent_team_id",
                "side",
                "goals_for",
                "goals_against",
                "result",
                "points",
                "tournament_mode",
            ]
        )
    return pd.DataFrame(rows)


def aggregate_team_success(match_rows: pd.DataFrame, competition: str) -> pd.DataFrame:
    if match_rows.empty:
        raise ValueError(f"No team match rows available for {competition}.")
    rows = []
    tournament_mode = competition in TOURNAMENT_COMPETITIONS
    for team_id, group in match_rows.groupby("team_id"):
        matches_played = int(group["match_id"].nunique())
        wins = int((group["result"] == "win").sum())
        draws = int((group["result"] == "draw").sum())
        losses = int((group["result"] == "loss").sum())
        goals_for = int(group["goals_for"].sum())
        goals_against = int(group["goals_against"].sum())
        points = int(group["points"].sum())
        rows.append(
            {
                "competition": competition,
                "team_id": int(team_id),
                "matches_played": matches_played,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "goals_for": goals_for,
                "goals_against": goals_against,
                "goal_difference": goals_for - goals_against,
                "points": points,
                "points_per_match": safe_divide(points, matches_played),
                "goal_difference_per_match": safe_divide(goals_for - goals_against, matches_played),
                "goals_for_per_match": safe_divide(goals_for, matches_played),
                "goals_against_per_match": safe_divide(goals_against, matches_played),
                "tournament_mode": tournament_mode,
            }
        )

    table = pd.DataFrame(rows)
    table = table.sort_values(
        ["points", "goal_difference", "goals_for", "goals_against"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    table["rank_in_competition"] = np.arange(1, len(table) + 1)
    if len(table) == 1:
        table["rank_percentile"] = 1.0
    else:
        table["rank_percentile"] = (len(table) - table["rank_in_competition"]) / (len(table) - 1)
    table["champion"] = table["rank_in_competition"].eq(1)
    table["top_4_or_equivalent"] = False
    if not tournament_mode:
        top_n = min(4, len(table))
        table["top_4_or_equivalent"] = table["rank_in_competition"].le(top_n)
    return table


def validate_team_success_table(df: pd.DataFrame) -> None:
    required = {
        "competition",
        "team_id",
        "matches_played",
        "wins",
        "draws",
        "losses",
        "points",
        "rank_in_competition",
        "rank_percentile",
        "tournament_mode",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Team success table missing columns: {missing}")
    duplicates = df.duplicated(["competition", "team_id"]).sum()
    if duplicates:
        raise ValueError(f"Team success table has duplicated team-competition rows: {duplicates}")
    if df[["matches_played", "wins", "draws", "losses"]].lt(0).any().any():
        raise ValueError("Team success table contains negative match counts.")
    mismatch = df["matches_played"] != df["wins"] + df["draws"] + df["losses"]
    if mismatch.any():
        bad = df.loc[mismatch, ["competition", "team_id"]].to_dict("records")
        raise ValueError(f"Team success W/D/L counts do not sum to matches: {bad[:5]}")
    validate_domestic_competitions(df)


def validate_domestic_competitions(df: pd.DataFrame) -> None:
    domestic = df[~df["tournament_mode"]].copy()
    for competition, group in domestic.groupby("competition"):
        team_count = group["team_id"].nunique()
        if competition == "Germany":
            if team_count != 18:
                raise ValueError(f"Germany should have 18 Bundesliga teams, found {team_count}.")
        elif team_count != 20:
            raise ValueError(f"{competition} should have 20 domestic teams, found {team_count}.")
        matches = int(group["matches_played"].sum() / 2)
        draws = int(group["draws"].sum() / 2)
        expected_points = matches * 3 - draws
        actual_points = int(group["points"].sum())
        if actual_points != expected_points:
            raise ValueError(
                f"{competition} point total is implausible: expected {expected_points}, found {actual_points}."
            )


def build_team_success_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"metric": "team_competition_rows", "value": len(df), "notes": "All competitions"},
        {"metric": "domestic_team_competition_rows", "value": int((~df["tournament_mode"]).sum()), "notes": "Main modelling rows"},
        {"metric": "tournament_team_competition_rows", "value": int(df["tournament_mode"].sum()), "notes": "Appendix/tournament rows"},
        {"metric": "domestic_competitions", "value": ", ".join(DOMESTIC_COMPETITIONS), "notes": "Used by default for modelling"},
        {"metric": "tournament_competitions", "value": ", ".join(TOURNAMENT_COMPETITIONS), "notes": "Excluded from default domestic model"},
        {"metric": "betting_odds_used", "value": "no", "notes": "No betting or gambling data used"},
    ]
    return pd.DataFrame(rows)


def build_team_success_by_competition(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for competition, group in df.groupby("competition"):
        rows.append(
            {
                "competition": competition,
                "tournament_mode": bool(group["tournament_mode"].iloc[0]),
                "teams": int(group["team_id"].nunique()),
                "matches_played_total_team_rows": int(group["matches_played"].sum()),
                "matches_played_actual": int(group["matches_played"].sum() / 2),
                "points_total": int(group["points"].sum()),
                "max_points": int(group["points"].max()),
                "champion": group.sort_values("rank_in_competition").iloc[0].get("team_name", ""),
                "avg_points_per_match": round(float(group["points_per_match"].mean()), 3),
            }
        )
    return pd.DataFrame(rows).sort_values(["tournament_mode", "competition"])


def load_team_lookup(root: Path = WYSCOUT_EXTERNAL_DIR) -> pd.DataFrame:
    teams = load_teams(root)
    if "wyId" not in teams.columns:
        return pd.DataFrame(columns=["team_id", "team_name", "team_official_name"])
    name_col = "name" if "name" in teams.columns else "wyId"
    official_col = "officialName" if "officialName" in teams.columns else name_col
    return (
        teams[["wyId", name_col, official_col]]
        .rename(columns={"wyId": "team_id", name_col: "team_name", official_col: "team_official_name"})
        .drop_duplicates("team_id")
    )


def ensure_dict(value: object) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def safe_int(value: object, default: int = 0) -> int:
    if value is None or pd.isna(value):
        return default
    if isinstance(value, str) and value.lower() in {"null", "none", ""}:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(float(numerator) / float(denominator), 6)
