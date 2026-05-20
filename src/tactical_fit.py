from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd


FORMATION_SLOTS: dict[str, list[str]] = {
    "4-3-3": [
        "goalkeeper",
        "centre_back",
        "centre_back",
        "fullback",
        "fullback",
        "holding_midfielder",
        "progressor_midfielder",
        "creator_midfielder",
        "wide_forward",
        "wide_forward",
        "striker",
    ],
    "4-2-3-1": [
        "goalkeeper",
        "centre_back",
        "centre_back",
        "fullback",
        "fullback",
        "holding_midfielder",
        "progressor_midfielder",
        "creator_midfielder",
        "wide_forward",
        "wide_forward",
        "striker",
    ],
    "4-4-2": [
        "goalkeeper",
        "centre_back",
        "centre_back",
        "fullback",
        "fullback",
        "wide_midfielder",
        "central_midfielder",
        "central_midfielder",
        "wide_midfielder",
        "striker",
        "striker",
    ],
    "3-4-3": [
        "goalkeeper",
        "centre_back",
        "centre_back",
        "centre_back",
        "wingback",
        "wingback",
        "central_midfielder",
        "central_midfielder",
        "wide_forward",
        "wide_forward",
        "striker",
    ],
    "3-5-2": [
        "goalkeeper",
        "centre_back",
        "centre_back",
        "centre_back",
        "wingback",
        "wingback",
        "holding_midfielder",
        "progressor_midfielder",
        "creator_midfielder",
        "striker",
        "striker",
    ],
    "4-1-4-1": [
        "goalkeeper",
        "centre_back",
        "centre_back",
        "fullback",
        "fullback",
        "holding_midfielder",
        "wide_midfielder",
        "progressor_midfielder",
        "creator_midfielder",
        "wide_midfielder",
        "striker",
    ],
}

ARCHETYPE_TACTICAL_ROLES = {
    "Duel-heavy wide forward": ["wide_forward", "wide_midfielder"],
    "High-pressure shooting forward": ["striker", "wide_forward"],
    "Duel-heavy target striker": ["striker"],
    "Shot-heavy central finisher": ["striker"],
    "Creative shooting forward": ["wide_forward", "striker"],
    "Creative inside forward": ["wide_forward", "creator_midfielder"],
    "Ball-winning wide defender": ["fullback", "wingback"],
    "Conservative long-ball fullback": ["fullback"],
    "Secure possession centre back": ["centre_back"],
    "Long-ball aerial stopper": ["centre_back"],
    "Possession fullback": ["fullback", "wingback"],
    "Crossing chance-creation fullback": ["wingback", "fullback", "wide_midfielder"],
    "Wide crossing midfielder": ["wide_midfielder", "wingback"],
    "Advanced creative midfielder": ["creator_midfielder", "central_midfielder"],
    "Combative box-to-box midfielder": ["central_midfielder", "holding_midfielder"],
    "High-volume possession progressor": ["progressor_midfielder", "central_midfielder"],
    "Ball-winning holding midfielder": ["holding_midfielder", "central_midfielder"],
    "Defensive possession midfielder": ["holding_midfielder", "progressor_midfielder"],
    "Goalkeeper": ["goalkeeper"],
}


def build_tactical_role_mapping(archetype_mapping: pd.DataFrame, gk_summary: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    labels = set(archetype_mapping["final_manual_label"]) if "final_manual_label" in archetype_mapping.columns else set()
    for label in sorted(labels):
        roles = ARCHETYPE_TACTICAL_ROLES.get(label, [])
        rows.append(
            {
                "final_manual_label": label,
                "role_group": archetype_mapping.loc[archetype_mapping["final_manual_label"] == label, "role_group"].iloc[0],
                "tactical_roles": "; ".join(roles),
                "mapping_status": "mapped" if roles else "unmapped",
            }
        )
    rows.append(
        {
            "final_manual_label": "Goalkeeper",
            "role_group": "goalkeeper",
            "tactical_roles": "goalkeeper",
            "mapping_status": "mapped",
        }
    )
    if gk_summary is not None and not gk_summary.empty and "final_gk_label" in gk_summary.columns:
        for label in sorted(gk_summary["final_gk_label"].dropna().unique()):
            rows.append(
                {
                    "final_manual_label": label,
                    "role_group": "goalkeeper",
                    "tactical_roles": "goalkeeper",
                    "mapping_status": "mapped_gk_label",
                }
            )
    return pd.DataFrame(rows).drop_duplicates("final_manual_label")


def score_formations_for_squad(squad: pd.DataFrame, tactical_mapping: pd.DataFrame, squad_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    mapping = tactical_mapping.set_index("final_manual_label")["tactical_roles"].to_dict()
    player_roles = []
    for _, row in squad.iterrows():
        label = player_archetype_label(row)
        roles = [role.strip() for role in str(mapping.get(label, "")).split(";") if role.strip()]
        if not roles and str(row.get("role_group", "")).lower() == "goalkeeper":
            roles = ["goalkeeper"]
        player_roles.append((row, roles, label))

    score_rows = []
    assignment_rows = []
    for formation, slots in FORMATION_SLOTS.items():
        assignments = greedy_assign_slots(player_roles, slots)
        filled = sum(1 for assignment in assignments if assignment["player"])
        unnatural = sum(1 for assignment in assignments if assignment["assignment_type"] == "role_group_fallback")
        score = max(0.0, (filled / len(slots)) - 0.05 * unnatural)
        weak = [assignment["slot_role"] for assignment in assignments if not assignment["player"]]
        score_rows.append(
            {
                "squad": squad_name,
                "formation": formation,
                "fit_score": round(score, 4),
                "filled_slots": filled,
                "required_slots": len(slots),
                "unfilled_slots": len(slots) - filled,
                "role_group_fallbacks": unnatural,
                "strong_roles": "; ".join(sorted(set(a["slot_role"] for a in assignments if a["player"]))),
                "weak_or_missing_roles": "; ".join(weak),
                "caveats": "Interpretable role-slot fit; not a coach model.",
            }
        )
        assignment_rows.extend(assignments_with_context(assignments, squad_name, formation))
    return pd.DataFrame(score_rows), pd.DataFrame(assignment_rows)


def greedy_assign_slots(player_roles: list[tuple[pd.Series, list[str], str]], slots: list[str]) -> list[dict[str, object]]:
    used: set[int] = set()
    assignments: list[dict[str, object] | None] = [None] * len(slots)
    # First fill natural role matches across the full formation. This avoids using
    # a specialist fullback or striker as an early fallback before their own slot
    # has had a chance to match directly.
    for slot_idx, slot in enumerate(slots, start=1):
        best_idx = None
        for idx, (row, roles, label) in enumerate(player_roles):
            if idx in used:
                continue
            if slot in roles:
                best_idx = idx
                break
        if best_idx is None:
            continue
        used.add(best_idx)
        row, roles, label = player_roles[best_idx]
        assignments[slot_idx - 1] = format_assignment(slot_idx, slot, row, label, "direct_role")

    for slot_idx, slot in enumerate(slots, start=1):
        if assignments[slot_idx - 1] is not None:
            continue
        best_idx = None
        for idx, (row, roles, label) in enumerate(player_roles):
            if idx in used:
                continue
            if compatible_role_group(slot, row):
                best_idx = idx
                break
        if best_idx is None:
            assignments[slot_idx - 1] = empty_assignment(slot_idx, slot)
            continue
        used.add(best_idx)
        row, roles, label = player_roles[best_idx]
        assignments[slot_idx - 1] = format_assignment(slot_idx, slot, row, label, "role_group_fallback")
    return [assignment for assignment in assignments if assignment is not None]


def format_assignment(slot_idx: int, slot: str, row: pd.Series, label: str, assignment_type: str) -> dict[str, object]:
    return {
        "slot_index": slot_idx,
        "slot_role": slot,
        "player": row.get("player", ""),
        "team": row.get("team", ""),
        "archetype_label": label,
        "assignment_type": assignment_type,
        "role_group": row.get("role_group", infer_role_group(label)),
    }


def assignments_with_context(assignments: list[dict[str, object]], squad_name: str, formation: str) -> list[dict[str, object]]:
    rows = []
    for assignment in assignments:
        row = assignment.copy()
        row["squad"] = squad_name
        row["formation"] = formation
        rows.append(row)
    return rows


def empty_assignment(slot_index: int, slot: str) -> dict[str, object]:
    return {
        "slot_index": slot_index,
        "slot_role": slot,
        "player": "",
        "team": "",
        "archetype_label": "",
        "assignment_type": "unfilled",
        "role_group": "",
    }


def player_archetype_label(row: pd.Series) -> str:
    for column in ["final_gk_label", "final_manual_label", "requested_archetype", "best_matching_archetype"]:
        value = row.get(column, "")
        if pd.notna(value) and str(value).strip():
            if column == "final_gk_label":
                return str(value)
            if str(value) == "Goalkeeper":
                return "Goalkeeper"
            return str(value)
    return ""


def compatible_role_group(slot: str, row: pd.Series) -> bool:
    group = str(row.get("role_group", infer_role_group(player_archetype_label(row)))).lower()
    if slot == "goalkeeper":
        return group == "goalkeeper"
    if slot in {"centre_back", "fullback", "wingback"}:
        return group == "defender"
    if slot in {"holding_midfielder", "progressor_midfielder", "creator_midfielder", "central_midfielder", "wide_midfielder"}:
        return group == "midfielder"
    if slot in {"wide_forward", "striker"}:
        return group == "attacker"
    return False


def infer_role_group(label: str) -> str:
    text = str(label).lower()
    if "goalkeeper" in text:
        return "goalkeeper"
    if any(token in text for token in ["forward", "striker", "finisher"]):
        return "attacker"
    if any(token in text for token in ["midfielder", "progressor"]):
        return "midfielder"
    return "defender"


def formation_summary(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for squad, group in scores.groupby("squad"):
        ordered = group.sort_values("fit_score", ascending=False)
        best = ordered.iloc[0]
        second = ordered.iloc[1] if len(ordered) > 1 else best
        rows.append(
            {
                "squad": squad,
                "best_formation": best["formation"],
                "best_fit_score": best["fit_score"],
                "second_best_formation": second["formation"],
                "second_best_fit_score": second["fit_score"],
                "weak_or_missing_roles": best["weak_or_missing_roles"],
            }
        )
    return pd.DataFrame(rows)
