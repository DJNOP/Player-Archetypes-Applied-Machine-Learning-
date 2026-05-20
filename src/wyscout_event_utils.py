from __future__ import annotations

import pandas as pd

from src.wyscout_loader import list_available_competitions, load_events


def load_all_wyscout_events(competitions: list[str] | None = None) -> pd.DataFrame:
    competitions = competitions or list_available_competitions()
    frames = []
    for competition in competitions:
        events = load_events(competition)
        events = events.copy()
        events["competition"] = competition
        frames.append(events)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
