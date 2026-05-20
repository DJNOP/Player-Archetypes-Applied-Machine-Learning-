from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.team_composition import HIGH_LEVEL_ARCHETYPE_GROUPS, safe_feature_name


ARCHETYPE_ROLE_DETAILS: dict[str, dict[str, str]] = {
    "Duel-heavy wide forward": {
        "role_group": "attacker",
        "squad_role": "wide forward",
        "role_family": "wide players",
        "description": "Wide forward profile built around duels, carries, and direct attacking involvement.",
    },
    "High-pressure shooting forward": {
        "role_group": "attacker",
        "squad_role": "pressing forward",
        "role_family": "forwards/finishers",
        "description": "Forward profile with shooting volume and defensive/off-ball pressure signals.",
    },
    "Duel-heavy target striker": {
        "role_group": "attacker",
        "squad_role": "target striker",
        "role_family": "forwards/finishers",
        "description": "Central forward profile with duel volume and target-player characteristics.",
    },
    "Shot-heavy central finisher": {
        "role_group": "attacker",
        "squad_role": "central finisher",
        "role_family": "forwards/finishers",
        "description": "Penalty-box or central-finishing profile with high shot involvement.",
    },
    "Creative shooting forward": {
        "role_group": "attacker",
        "squad_role": "creative forward",
        "role_family": "creators/forwards",
        "description": "Forward profile combining shots with chance creation and connective actions.",
    },
    "Creative inside forward": {
        "role_group": "attacker",
        "squad_role": "inside forward",
        "role_family": "wide creators",
        "description": "Inverted or inside-forward profile with creative and shooting actions.",
    },
    "Ball-winning wide defender": {
        "role_group": "defender",
        "squad_role": "ball-winning fullback",
        "role_family": "fullbacks",
        "description": "Wide defender profile with defensive duels, tackles, and ball-winning actions.",
    },
    "Conservative long-ball fullback": {
        "role_group": "defender",
        "squad_role": "conservative fullback",
        "role_family": "fullbacks",
        "description": "Fullback profile with more conservative progression and long passing.",
    },
    "Secure possession centre back": {
        "role_group": "defender",
        "squad_role": "possession centre back",
        "role_family": "centre backs",
        "description": "Centre-back profile associated with secure possession and build-up play.",
    },
    "Long-ball aerial stopper": {
        "role_group": "defender",
        "squad_role": "aerial stopper",
        "role_family": "centre backs",
        "description": "Centre-back profile with aerial, clearance, and long-ball defensive traits.",
    },
    "Possession fullback": {
        "role_group": "defender",
        "squad_role": "possession fullback",
        "role_family": "fullbacks/progressors",
        "description": "Fullback profile associated with possession circulation and progression.",
    },
    "Crossing chance-creation fullback": {
        "role_group": "defender",
        "squad_role": "attacking fullback",
        "role_family": "fullbacks/wide creators",
        "description": "Fullback profile with crossing and chance-creation involvement.",
    },
    "Wide crossing midfielder": {
        "role_group": "midfielder",
        "squad_role": "wide midfielder",
        "role_family": "wide creators",
        "description": "Midfield profile providing width, crossing, and chance creation.",
    },
    "Advanced creative midfielder": {
        "role_group": "midfielder",
        "squad_role": "advanced creator",
        "role_family": "creators",
        "description": "Advanced midfield profile with creative passing and final-third involvement.",
    },
    "Combative box-to-box midfielder": {
        "role_group": "midfielder",
        "squad_role": "box-to-box midfielder",
        "role_family": "central midfielders",
        "description": "Midfield profile combining duels, ball-winning, and broader two-way involvement.",
    },
    "High-volume possession progressor": {
        "role_group": "midfielder",
        "squad_role": "possession progressor",
        "role_family": "progressors",
        "description": "High-volume central profile associated with possession and progression.",
    },
    "Ball-winning holding midfielder": {
        "role_group": "midfielder",
        "squad_role": "holding ball-winner",
        "role_family": "holding midfielders",
        "description": "Holding-midfield profile focused on ball-winning and defensive coverage.",
    },
    "Defensive possession midfielder": {
        "role_group": "midfielder",
        "squad_role": "defensive possession midfielder",
        "role_family": "holding midfielders/progressors",
        "description": "Deeper midfield profile combining defensive work with secure possession.",
    },
}

ROLE_TARGET_SHARES = {
    "defender": 0.36,
    "midfielder": 0.36,
    "attacker": 0.28,
}

BALANCED_ROLE_COUNT_TARGETS = {
    "target_player_count_11": {"defender": 4, "midfielder": 4, "attacker": 3},
    "target_player_count_15": {"defender": 5, "midfielder": 5, "attacker": 5},
    "target_player_count_23": {"defender": 8, "midfielder": 8, "attacker": 7},
}

GOALKEEPER_COUNT_TARGETS = {
    "target_player_count_11": 1,
    "target_player_count_15": 2,
    "target_player_count_23": 3,
}

MODEL_INFORMED_FEATURES = [
    "share_possession_fullback",
    "possession_progressor_share",
    "minutes_share_crossing_chance_creation_fullback",
    "minutes_share_secure_possession_centre_back",
]


def build_archetype_role_mapping(label_mapping: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in label_mapping.iterrows():
        label = row["final_manual_label"]
        details = ARCHETYPE_ROLE_DETAILS.get(label)
        if details is None:
            raise ValueError(f"Missing squad-role mapping for archetype label: {label}")
        rows.append(
            {
                "final_archetype_id": row.get("final_archetype_id", ""),
                "final_manual_label": label,
                "role_group": details["role_group"],
                "squad_role": details["squad_role"],
                "role_family": details["role_family"],
                "description": details["description"],
            }
        )
    mapping = pd.DataFrame(rows)
    if mapping["final_manual_label"].duplicated().any():
        raise ValueError("Archetype squad-role mapping contains duplicate manual labels.")
    return mapping


def build_successful_squad_templates(
    composition: pd.DataFrame,
    role_mapping: pd.DataFrame,
    stability: pd.DataFrame | None = None,
    top_bottom: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    top_template = build_top_quartile_template(composition, role_mapping)
    model_template = build_model_informed_template(top_template, role_mapping, stability, top_bottom)
    balanced_template = build_balanced_template(top_template, role_mapping)
    return {
        "top_quartile": top_template,
        "model_informed": model_template,
        "balanced": balanced_template,
    }


def build_top_quartile_template(composition: pd.DataFrame, role_mapping: pd.DataFrame) -> pd.DataFrame:
    domestic = filter_domestic(composition)
    threshold = domestic["points_per_match"].quantile(0.75)
    top = domestic[domestic["points_per_match"] >= threshold].copy()
    if top.empty:
        raise ValueError("No top-quartile domestic teams available for squad template.")

    shares = {}
    for label in role_mapping["final_manual_label"]:
        column = f"minutes_share_{safe_feature_name(label)}"
        shares[label] = float(top[column].mean()) if column in top.columns else 0.0
    shares = normalize_shares(shares)
    notes = {
        label: f"Mean minute-weighted share among {len(top)} top-quartile domestic teams."
        for label in shares
    }
    return finalize_template(
        shares,
        role_mapping,
        evidence_source="top_quartile_domestic_points_per_match",
        notes=notes,
    )


def build_model_informed_template(
    top_template: pd.DataFrame,
    role_mapping: pd.DataFrame,
    stability: pd.DataFrame | None = None,
    top_bottom: pd.DataFrame | None = None,
) -> pd.DataFrame:
    shares = dict(zip(top_template["final_manual_label"], top_template["target_minutes_share"]))
    boosts = {label: 1.0 for label in shares}
    reasons = {label: ["Top-quartile empirical base"] for label in shares}

    positive_features = infer_positive_features(top_bottom)
    stable_features = infer_stable_features(stability)
    emphasized = set(MODEL_INFORMED_FEATURES) | (stable_features & positive_features)

    for feature in sorted(emphasized):
        mapped_labels = feature_to_archetype_labels(feature, role_mapping)
        if not mapped_labels:
            continue
        boost = 1.08
        if feature in MODEL_INFORMED_FEATURES:
            boost = 1.15
        for label in mapped_labels:
            if label not in boosts:
                continue
            boosts[label] *= boost
            reasons[label].append(f"Emphasized by `{feature}`")

    adjusted = {label: min(shares[label] * boosts[label], 0.18) for label in shares}
    adjusted = normalize_shares(adjusted)
    notes = {label: "; ".join(reasons[label]) for label in adjusted}
    return finalize_template(
        adjusted,
        role_mapping,
        evidence_source="top_quartile_plus_phase_3_2_stability",
        notes=notes,
    )


def build_balanced_template(top_template: pd.DataFrame, role_mapping: pd.DataFrame) -> pd.DataFrame:
    top_shares = dict(zip(top_template["final_manual_label"], top_template["target_minutes_share"]))
    balanced = {}
    notes = {}
    for role_group, role_target in ROLE_TARGET_SHARES.items():
        labels = role_mapping.loc[role_mapping["role_group"] == role_group, "final_manual_label"].tolist()
        role_top = {label: top_shares.get(label, 0.0) for label in labels}
        role_top_sum = sum(role_top.values())
        if role_top_sum == 0:
            role_distribution = {label: 1.0 / len(labels) for label in labels}
        else:
            role_distribution = {label: value / role_top_sum for label, value in role_top.items()}
        uniform = 1.0 / len(labels)
        blended = {label: 0.7 * role_distribution[label] + 0.3 * uniform for label in labels}
        capped = cap_within_group(blended, cap=0.34)
        for label, within_role_share in capped.items():
            balanced[label] = role_target * within_role_share
            notes[label] = (
                f"Role-balanced template: {role_group} target share {role_target:.2f}, "
                "distributed from top-quartile archetype mix with smoothing."
            )
    balanced = normalize_shares(balanced)
    template = finalize_template(
        balanced,
        role_mapping,
        evidence_source="role_balanced_top_quartile_template",
        notes=notes,
    )
    template = apply_role_aware_count_targets(template, BALANCED_ROLE_COUNT_TARGETS)
    validate_template(template)
    return template


def finalize_template(
    shares: dict[str, float],
    role_mapping: pd.DataFrame,
    evidence_source: str,
    notes: dict[str, str],
) -> pd.DataFrame:
    mapping = role_mapping.set_index("final_manual_label")
    shares = normalize_shares(shares)
    counts_11 = allocate_integer_counts(shares, 11)
    counts_15 = allocate_integer_counts(shares, 15)
    counts_23 = allocate_integer_counts(shares, 23)
    rows = []
    for label in role_mapping["final_manual_label"]:
        rows.append(
            {
                "final_manual_label": label,
                "role_group": mapping.loc[label, "role_group"],
                "target_minutes_share": round(float(shares.get(label, 0.0)), 6),
                "target_player_count_11": int(counts_11.get(label, 0)),
                "target_player_count_15": int(counts_15.get(label, 0)),
                "target_player_count_23": int(counts_23.get(label, 0)),
                "evidence_source": evidence_source,
                "notes": notes.get(label, ""),
            }
        )
    template = pd.DataFrame(rows)
    validate_template(template)
    return template


def filter_domestic(composition: pd.DataFrame) -> pd.DataFrame:
    required = {"competition", "team_id", "points_per_match", "tournament_mode"}
    missing = sorted(required - set(composition.columns))
    if missing:
        raise ValueError(f"Composition table missing required columns: {missing}")
    domestic = composition[composition["tournament_mode"] == False].copy()  # noqa: E712
    if domestic.empty:
        raise ValueError("No domestic rows available in team composition table.")
    return domestic


def infer_stable_features(stability: pd.DataFrame | None) -> set[str]:
    if stability is None or stability.empty:
        return set()
    required = {"feature", "importance_mean", "top_10_rate"}
    if not required.issubset(stability.columns):
        return set()
    work = stability.copy()
    work["importance_mean"] = pd.to_numeric(work["importance_mean"], errors="coerce")
    work["top_10_rate"] = pd.to_numeric(work["top_10_rate"], errors="coerce")
    return set(work.loc[(work["importance_mean"] > 0) & (work["top_10_rate"] >= 0.3), "feature"])


def infer_positive_features(top_bottom: pd.DataFrame | None) -> set[str]:
    if top_bottom is None or top_bottom.empty or "feature" not in top_bottom.columns:
        return set(MODEL_INFORMED_FEATURES)
    if "top_minus_bottom" in top_bottom.columns:
        work = top_bottom.copy()
        work["top_minus_bottom"] = pd.to_numeric(work["top_minus_bottom"], errors="coerce")
        return set(work.loc[work["top_minus_bottom"] > 0, "feature"])
    pivot = top_bottom.pivot(index="feature", columns="team_group", values="mean_value")
    if {"top_quartile", "bottom_quartile"}.issubset(pivot.columns):
        return set(pivot.loc[pivot["top_quartile"] > pivot["bottom_quartile"]].index)
    return set()


def feature_to_archetype_labels(feature: str, role_mapping: pd.DataFrame) -> list[str]:
    labels = set(role_mapping["final_manual_label"])
    for prefix in ["minutes_share_", "share_", "count_"]:
        if feature.startswith(prefix):
            suffix = feature.removeprefix(prefix)
            for label in labels:
                if safe_feature_name(label) == suffix:
                    return [label]
    group_name = feature.removesuffix("_share")
    if group_name in HIGH_LEVEL_ARCHETYPE_GROUPS:
        return [label for label in HIGH_LEVEL_ARCHETYPE_GROUPS[group_name] if label in labels]
    if feature == "defender_minutes_share":
        return role_mapping.loc[role_mapping["role_group"] == "defender", "final_manual_label"].tolist()
    if feature == "midfielder_minutes_share":
        return role_mapping.loc[role_mapping["role_group"] == "midfielder", "final_manual_label"].tolist()
    if feature == "attacker_minutes_share":
        return role_mapping.loc[role_mapping["role_group"] == "attacker", "final_manual_label"].tolist()
    return []


def normalize_shares(shares: dict[str, float]) -> dict[str, float]:
    cleaned = {label: max(0.0, float(value)) for label, value in shares.items()}
    total = sum(cleaned.values())
    if total <= 0:
        equal = 1.0 / len(cleaned)
        return {label: equal for label in cleaned}
    return {label: value / total for label, value in cleaned.items()}


def cap_within_group(shares: dict[str, float], cap: float) -> dict[str, float]:
    capped = {label: min(value, cap) for label, value in shares.items()}
    remaining = 1.0 - sum(capped.values())
    if remaining <= 0:
        return normalize_shares(capped)
    uncapped = [label for label, value in shares.items() if value < cap]
    if not uncapped:
        return normalize_shares(capped)
    uncapped_total = sum(shares[label] for label in uncapped)
    if uncapped_total <= 0:
        add = remaining / len(uncapped)
        return {label: capped[label] + (add if label in uncapped else 0.0) for label in shares}
    for label in uncapped:
        capped[label] += remaining * shares[label] / uncapped_total
    return normalize_shares(capped)


def allocate_integer_counts(shares: dict[str, float], total_count: int) -> dict[str, int]:
    raw = {label: value * total_count for label, value in shares.items()}
    counts = {label: int(math.floor(value)) for label, value in raw.items()}
    remainder = total_count - sum(counts.values())
    order = sorted(raw, key=lambda label: (raw[label] - counts[label], raw[label]), reverse=True)
    for label in order[:remainder]:
        counts[label] += 1
    return counts


def validate_template(template: pd.DataFrame) -> None:
    required = {
        "final_manual_label",
        "role_group",
        "target_minutes_share",
        "target_player_count_11",
        "target_player_count_15",
        "target_player_count_23",
        "evidence_source",
        "notes",
    }
    missing = sorted(required - set(template.columns))
    if missing:
        raise ValueError(f"Squad template missing required columns: {missing}")
    total_share = float(template["target_minutes_share"].sum())
    if not np.isclose(total_share, 1.0, atol=0.01):
        raise ValueError(f"Squad template shares must sum to 1, found {total_share:.4f}.")
    for column, expected in {
        "target_player_count_11": 11,
        "target_player_count_15": 15,
        "target_player_count_23": 23,
    }.items():
        if (template[column] < 0).any():
            raise ValueError(f"{column} contains negative counts.")
        if int(template[column].sum()) != expected:
            raise ValueError(f"{column} should sum to {expected}, found {template[column].sum()}.")


def apply_role_aware_count_targets(
    template: pd.DataFrame,
    role_count_targets: dict[str, dict[str, int]],
) -> pd.DataFrame:
    template = template.copy()
    for count_column, role_targets in role_count_targets.items():
        template[count_column] = 0
        for role_group, role_total in role_targets.items():
            mask = template["role_group"] == role_group
            role_shares = dict(zip(template.loc[mask, "final_manual_label"], template.loc[mask, "target_minutes_share"]))
            role_shares = normalize_shares(role_shares)
            role_counts = allocate_integer_counts(role_shares, role_total)
            for label, count in role_counts.items():
                template.loc[template["final_manual_label"] == label, count_column] = int(count)
    return template


def role_balance_table(templates: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for template_name, template in templates.items():
        for role_group, group in template.groupby("role_group"):
            rows.append(
                {
                    "template": template_name,
                    "role_group": role_group,
                    "target_minutes_share": float(group["target_minutes_share"].sum()),
                    "target_player_count_23": int(group["target_player_count_23"].sum()),
                }
            )
    return pd.DataFrame(rows)


def add_goalkeeper_slot_to_template(template: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of an outfield template with explicit goalkeeper slots."""
    result = template.copy()
    outfield_totals = {
        column: total - GOALKEEPER_COUNT_TARGETS[column]
        for column, total in {
            "target_player_count_11": 11,
            "target_player_count_15": 15,
            "target_player_count_23": 23,
        }.items()
    }
    shares = dict(zip(result["final_manual_label"], result["target_minutes_share"]))
    for column, total in outfield_totals.items():
        counts = allocate_integer_counts(shares, total)
        result[column] = result["final_manual_label"].map(counts).fillna(0).astype(int)
    gk_row = {
        "final_manual_label": "Goalkeeper",
        "role_group": "goalkeeper",
        "target_minutes_share": 0.0,
        "target_player_count_11": GOALKEEPER_COUNT_TARGETS["target_player_count_11"],
        "target_player_count_15": GOALKEEPER_COUNT_TARGETS["target_player_count_15"],
        "target_player_count_23": GOALKEEPER_COUNT_TARGETS["target_player_count_23"],
        "evidence_source": "goalkeeper_slot_extension",
        "notes": "Goalkeeper slots added separately from frozen outfield archetypes.",
    }
    return pd.concat([result, pd.DataFrame([gk_row])], ignore_index=True)


def format_label_for_feature(feature: str) -> str:
    text = re.sub(r"^(minutes_share_|share_|count_)", "", feature)
    return text.replace("_", " ")


def write_archetype_mapping_doc(mapping: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Squad Template Archetype Mapping",
        "",
        "This mapping translates the 18 frozen Wyscout manual archetype labels into broad football squad roles for Phase 4.1. It does not change the frozen labels or rerun clustering.",
        "",
        "| Final manual label | Role group | Squad role | Role family | Interpretation |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, row in mapping.iterrows():
        lines.append(
            f"| {row['final_manual_label']} | {row['role_group']} | {row['squad_role']} | "
            f"{row['role_family']} | {row['description']} |"
        )
    lines.extend(
        [
            "",
            "The mapping is used for squad-template balancing and available-data candidate selection. It is a football interpretation layer over unsupervised archetypes, not a causal statement about team success.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
