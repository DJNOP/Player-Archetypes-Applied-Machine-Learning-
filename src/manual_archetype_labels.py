from __future__ import annotations

import pandas as pd


FINAL_MANUAL_LABELS: dict[str, str] = {
    "attacker_0_s0": "Duel-heavy wide forward",
    "attacker_0_s1": "High-pressure shooting forward",
    "attacker_1_s0": "Duel-heavy target striker",
    "attacker_1_s1": "Shot-heavy central finisher",
    "attacker_2_s0": "Creative shooting forward",
    "attacker_2_s1": "Creative inside forward",
    "defender_0_s0": "Ball-winning wide defender",
    "defender_0_s1": "Conservative long-ball fullback",
    "defender_1_s0": "Secure possession centre back",
    "defender_1_s1": "Long-ball aerial stopper",
    "defender_2_s0": "Possession fullback",
    "defender_2_s1": "Crossing chance-creation fullback",
    "midfielder_0_s0": "Wide crossing midfielder",
    "midfielder_0_s1": "Advanced creative midfielder",
    "midfielder_1_s0": "Combative box-to-box midfielder",
    "midfielder_1_s1": "High-volume possession progressor",
    "midfielder_2_s0": "Ball-winning holding midfielder",
    "midfielder_2_s1": "Defensive possession midfielder",
}


def build_manual_label_mapping() -> pd.DataFrame:
    rows = [
        {
            "final_archetype_id": archetype_id,
            "final_manual_label": label,
            "label_status": "manual_frozen",
        }
        for archetype_id, label in sorted(FINAL_MANUAL_LABELS.items())
    ]
    return pd.DataFrame(rows)


def validate_manual_label_mapping(mapping: pd.DataFrame) -> None:
    required = {"final_archetype_id", "final_manual_label", "label_status"}
    missing = sorted(required - set(mapping.columns))
    if missing:
        raise ValueError(f"Manual label mapping missing columns: {missing}")
    if len(mapping) != 18:
        raise ValueError(f"Expected 18 manual label rows, found {len(mapping)}.")
    if mapping["final_archetype_id"].nunique() != 18:
        raise ValueError("Manual label mapping must cover 18 unique archetype ids.")
    if mapping["final_manual_label"].isna().any():
        raise ValueError("Manual label mapping contains missing labels.")
    if mapping["final_manual_label"].nunique() != 18:
        duplicates = (
            mapping["final_manual_label"]
            .value_counts()
            .loc[lambda counts: counts > 1]
            .index.tolist()
        )
        raise ValueError(f"Manual labels must be unique. Duplicates: {duplicates}")
    if set(mapping["label_status"]) != {"manual_frozen"}:
        raise ValueError("All manual labels must have label_status='manual_frozen'.")


def apply_manual_labels(players: pd.DataFrame, mapping: pd.DataFrame | None = None) -> pd.DataFrame:
    if "final_archetype_id" not in players.columns:
        raise ValueError("Wyscout final archetype table is missing final_archetype_id.")
    mapping = mapping.copy() if mapping is not None else build_manual_label_mapping()
    validate_manual_label_mapping(mapping)
    result = players.merge(mapping, on="final_archetype_id", how="left", validate="many_to_one")
    validate_labeled_players(players, result)
    return result


def validate_labeled_players(source: pd.DataFrame, labeled: pd.DataFrame) -> None:
    if len(source) != len(labeled):
        raise ValueError(f"Row count changed after labeling: {len(source)} -> {len(labeled)}.")
    missing_ids = sorted(set(source["final_archetype_id"].dropna()) - set(FINAL_MANUAL_LABELS))
    if missing_ids:
        raise ValueError(f"Missing manual labels for archetype ids: {missing_ids}")
    if labeled["final_manual_label"].isna().any():
        missing = sorted(labeled.loc[labeled["final_manual_label"].isna(), "final_archetype_id"].dropna().unique())
        raise ValueError(f"Missing manual labels after merge: {missing}")
    if labeled["final_manual_label"].nunique() != 18:
        raise ValueError("Labeled output must contain exactly 18 unique manual labels.")
    if labeled["final_archetype_id"].nunique() != 18:
        raise ValueError("Labeled output must contain exactly 18 unique final archetype ids.")
    if set(labeled["label_status"]) != {"manual_frozen"}:
        raise ValueError("All labeled rows must have label_status='manual_frozen'.")
