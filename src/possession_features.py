from __future__ import annotations

import numpy as np
import pandas as pd

from src.wyscout_features import extract_tag_ids
from src.zone_features import add_position_columns, third_from_x


TAG_GOAL = 101
TERMINAL_EVENT_TOKENS = ("shot", "foul", "offside", "free kick", "corner", "throw in")


def period_order(value: object) -> int:
    text = str(value)
    mapping = {"1H": 1, "2H": 2, "E1": 3, "E2": 4, "P": 5}
    return mapping.get(text, 0)


def prepare_ordered_events(events: pd.DataFrame) -> pd.DataFrame:
    work = add_position_columns(events)
    if "competition" not in work.columns:
        work["competition"] = ""
    work = work.copy().reset_index(drop=False).rename(columns={"index": "event_order"})
    work["player_id"] = pd.to_numeric(work["playerId"], errors="coerce").astype("Int64")
    work["team_id"] = pd.to_numeric(work["teamId"], errors="coerce").astype("Int64")
    work["match_id"] = pd.to_numeric(work["matchId"], errors="coerce").astype("Int64")
    work["period_order"] = work["matchPeriod"].map(period_order) if "matchPeriod" in work.columns else 0
    work["event_sec"] = pd.to_numeric(work.get("eventSec", 0.0), errors="coerce").fillna(0.0)
    work["event_name_lower"] = work["eventName"].fillna("").astype(str).str.lower()
    work["sub_event_name_lower"] = work["subEventName"].fillna("").astype(str).str.lower()
    work["tag_ids"] = work["tags"].map(extract_tag_ids)
    return work.sort_values(["competition", "match_id", "period_order", "event_sec", "event_order"]).reset_index(drop=True)


def assign_possession_chains(events: pd.DataFrame, max_gap_seconds: float = 18.0) -> pd.DataFrame:
    work = prepare_ordered_events(events)
    terminal_previous = work["event_name_lower"].shift(1).fillna("").str.contains("|".join(TERMINAL_EVENT_TOKENS), na=False)
    same_match = work["match_id"].eq(work["match_id"].shift(1)) & work["period_order"].eq(work["period_order"].shift(1))
    same_team = work["team_id"].eq(work["team_id"].shift(1))
    time_gap = work["event_sec"] - work["event_sec"].shift(1).fillna(work["event_sec"])
    new_chain = (~same_match) | (~same_team) | terminal_previous | (time_gap > max_gap_seconds)
    work["possession_chain_id"] = new_chain.astype(int).cumsum()
    return work


def build_chain_table(events_with_chains: pd.DataFrame) -> pd.DataFrame:
    work = events_with_chains.copy()
    work["is_shot"] = work["event_name_lower"].eq("shot")
    work["is_goal"] = work["is_shot"] & work["tag_ids"].map(lambda tags: TAG_GOAL in tags)
    work["x_end_filled"] = pd.to_numeric(work["x_end"], errors="coerce").fillna(pd.to_numeric(work["x_start"], errors="coerce"))
    work["y_start_numeric"] = pd.to_numeric(work["y_start"], errors="coerce")
    work["centrality_component"] = 1 - (work["y_start_numeric"].sub(50).abs() / 50)
    grouped = work.groupby("possession_chain_id", sort=True)
    chains = grouped.agg(
        competition=("competition", "first"),
        match_id=("match_id", "first"),
        team_id=("team_id", "first"),
        events=("event_name_lower", "size"),
        first_event_sec=("event_sec", "first"),
        last_event_sec=("event_sec", "last"),
        x_start=("x_start", "first"),
        x_end=("x_end_filled", "last"),
        y_width_std=("y_start_numeric", "std"),
        centrality_proxy=("centrality_component", "mean"),
        shot_ending=("is_shot", "max"),
        goal_ending=("is_goal", "max"),
    ).reset_index()
    chains["duration_proxy"] = (chains["last_event_sec"] - chains["first_event_sec"]).clip(lower=0)
    chains["start_zone"] = chains["x_start"].map(third_from_x)
    chains["end_zone"] = chains["x_end"].map(third_from_x)
    chains["progressed"] = (pd.to_numeric(chains["x_end"], errors="coerce") - pd.to_numeric(chains["x_start"], errors="coerce")) >= 20
    chains["directness_proxy"] = (
        pd.to_numeric(chains["x_end"], errors="coerce") - pd.to_numeric(chains["x_start"], errors="coerce")
    ) / chains["events"].replace(0, np.nan)
    chains["width_proxy"] = chains["y_width_std"].fillna(0.0)
    return chains.drop(columns=["first_event_sec", "last_event_sec", "y_width_std"])


def build_player_possession_features(events: pd.DataFrame, labelled_players: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    events_with_chains = assign_possession_chains(events)
    chains = build_chain_table(events_with_chains)
    work = events_with_chains.merge(
        chains[
            [
                "possession_chain_id",
                "start_zone",
                "end_zone",
                "progressed",
                "shot_ending",
                "goal_ending",
                "directness_proxy",
            ]
        ],
        on="possession_chain_id",
        how="left",
    )
    work = work[pd.to_numeric(work["player_id"], errors="coerce").fillna(0).astype(int) > 0].copy()
    work["possession_start"] = work.groupby("possession_chain_id").cumcount().eq(0)
    work["chain_end_action"] = work.groupby("possession_chain_id").cumcount().eq(work.groupby("possession_chain_id")["possession_chain_id"].transform("size") - 1)
    work["final_third_chain_involvement"] = work["end_zone"].eq("attacking_third") | work["start_zone"].eq("attacking_third")
    work["direct_attack_involvement"] = pd.to_numeric(work["directness_proxy"], errors="coerce").fillna(0.0) >= 5
    work["possession_recycling_involvement"] = work["event_name_lower"].eq("pass") & work["start_zone"].eq("middle_third") & work["end_zone"].eq("middle_third")

    features = {
        "possession_starts": work["possession_start"],
        "possession_progressions": work["progressed"],
        "possession_ending_actions": work["chain_end_action"],
        "shot_chain_involvements": work["shot_ending"],
        "goal_chain_involvements": work["goal_ending"],
        "buildup_involvement": work["start_zone"].isin(["defensive_third", "middle_third"]) & work["event_name_lower"].eq("pass"),
        "final_third_chain_involvement": work["final_third_chain_involvement"],
        "direct_attack_involvement": work["direct_attack_involvement"],
        "possession_recycling_involvement": work["possession_recycling_involvement"],
    }
    for name, mask in features.items():
        work[name] = mask.astype(int)

    group_keys = ["competition", "player_id", "team_id"]
    counts = work.groupby(group_keys, as_index=False).agg(**{name: (name, "sum") for name in features})
    base = labelled_players[["row_key", "competition", "player_id", "team_id", "minutes"]].copy()
    base["player_id"] = pd.to_numeric(base["player_id"], errors="coerce").astype("Int64")
    base["team_id"] = pd.to_numeric(base["team_id"], errors="coerce").astype("Int64")
    merged = base.merge(counts, on=["competition", "player_id", "team_id"], how="left")
    count_columns = list(features)
    merged[count_columns] = merged[count_columns].fillna(0.0)
    minutes = pd.to_numeric(merged["minutes"], errors="coerce").replace(0, np.nan)
    for column in count_columns:
        merged[f"{column}_per90"] = merged[column] / minutes * 90.0
    merged = merged.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    summary = pd.DataFrame(
        [
            {"metric": "events", "value": len(events_with_chains)},
            {"metric": "possession_chains", "value": len(chains)},
            {"metric": "shot_ending_chains", "value": int(chains["shot_ending"].sum())},
            {"metric": "goal_ending_chains", "value": int(chains["goal_ending"].sum())},
            {"metric": "progressed_chains", "value": int(chains["progressed"].sum())},
            {"metric": "mean_chain_events", "value": float(chains["events"].mean())},
        ]
    )
    return merged, chains, summary
