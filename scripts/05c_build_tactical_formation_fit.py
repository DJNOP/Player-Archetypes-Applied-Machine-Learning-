import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DOCS_DIR,
    EXTERNAL_DATA_DIR,
    LATEST_FIGURES_DIR,
    LATEST_REPORTS_DIR,
    LATEST_TABLES_DIR,
    PROCESSED_DATA_DIR,
    WYSCOUT_PROCESSED_DATA_DIR,
)
from src.current_player_matching import select_current_squad, select_recent_goalkeepers_from_current_input  # noqa: E402
from src.player_matching import select_available_goalkeepers, select_players_for_template  # noqa: E402
from src.squad_templates import (  # noqa: E402
    add_goalkeeper_slot_to_template,
    build_archetype_role_mapping,
    build_successful_squad_templates,
)
from src.tactical_fit import build_tactical_role_mapping, formation_summary, score_formations_for_squad  # noqa: E402


LABELED_PLAYERS_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_labeled_wyscout.csv"
TEAM_COMPOSITION_PATH = WYSCOUT_PROCESSED_DATA_DIR / "team_archetype_composition_wyscout.csv"
GK_ARCHETYPES_PATH = PROCESSED_DATA_DIR / "goalkeepers" / "goalkeeper_archetypes.csv"
CURRENT_MATCHES_PATH = PROCESSED_DATA_DIR / "current_players" / "current_players_archetype_matches.csv"
CURRENT_INPUT_PATH = EXTERNAL_DATA_DIR / "current_players" / "current_player_features.csv"
REPORT_PATH = DOCS_DIR / "TACTICAL_FORMATION_FIT_REPORT.md"
EXTENSION_REPORT_PATH = DOCS_DIR / "GOALKEEPER_AND_TACTICS_EXTENSION_REPORT.md"


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    labeled_players = pd.read_csv(LABELED_PLAYERS_PATH)
    composition = pd.read_csv(TEAM_COMPOSITION_PATH)
    role_mapping = build_archetype_role_mapping(label_mapping_from_players(labeled_players))
    templates = build_successful_squad_templates(composition, role_mapping)
    balanced_with_gk = add_goalkeeper_slot_to_template(templates["balanced"])
    role_mapping.to_csv(LATEST_TABLES_DIR / "archetype_squad_role_mapping.csv", index=False)
    balanced_with_gk.to_csv(LATEST_TABLES_DIR / "squad_template_balanced_with_gk.csv", index=False)

    gk_archetypes = pd.read_csv(GK_ARCHETYPES_PATH) if GK_ARCHETYPES_PATH.exists() else pd.DataFrame()
    gk_summary = build_gk_summary(gk_archetypes)
    tactical_mapping = build_tactical_role_mapping(role_mapping, gk_summary)
    tactical_mapping.to_csv(LATEST_TABLES_DIR / "tactical_role_mapping.csv", index=False)

    available_squads = build_available_squads(labeled_players, role_mapping, balanced_with_gk, gk_archetypes)
    recent_squads = build_recent_squads(balanced_with_gk)

    scores_frames = []
    assignment_frames = []
    if "starting_xi" in available_squads:
        scores, assignments = score_formations_for_squad(available_squads["starting_xi"], tactical_mapping, "available_data_starting_xi")
        scores.to_csv(LATEST_TABLES_DIR / "formation_fit_scores_available_data.csv", index=False)
        assignments.to_csv(LATEST_TABLES_DIR / "formation_slot_assignments_available_data.csv", index=False)
        scores_frames.append(scores)
        assignment_frames.append(assignments)
    if "starting_xi" in recent_squads:
        scores, assignments = score_formations_for_squad(recent_squads["starting_xi"], tactical_mapping, "recent_players_starting_xi")
        scores.to_csv(LATEST_TABLES_DIR / "formation_fit_scores_recent_players.csv", index=False)
        assignments.to_csv(LATEST_TABLES_DIR / "formation_slot_assignments_recent_players.csv", index=False)
        scores_frames.append(scores)
        assignment_frames.append(assignments)

    template_xi = expand_template_to_pseudo_squad(balanced_with_gk, "target_player_count_11")
    template_scores, template_assignments = score_formations_for_squad(template_xi, tactical_mapping, "balanced_template_xi")
    template_scores.to_csv(LATEST_TABLES_DIR / "formation_fit_scores_templates.csv", index=False)
    template_assignments.to_csv(LATEST_TABLES_DIR / "formation_slot_assignments_templates.csv", index=False)
    scores_frames.append(template_scores)
    assignment_frames.append(template_assignments)

    all_scores = pd.concat(scores_frames, ignore_index=True)
    all_assignments = pd.concat(assignment_frames, ignore_index=True)
    plot_fit_scores(all_scores, LATEST_FIGURES_DIR / "formation_fit_score_comparison.png")
    plot_best_role_balance(all_assignments, all_scores, LATEST_FIGURES_DIR / "best_formation_role_balance.png")
    write_reports(all_scores, all_assignments, gk_archetypes, available_squads, recent_squads)
    copy_reports()

    best = formation_summary(all_scores).sort_values("best_fit_score", ascending=False).iloc[0]
    print("Tactical formation fit built.\n")
    print(f"Best overall formation: {best['best_formation']} ({best['squad']}, score={best['best_fit_score']})")
    print(f"Tactical mapping: {LATEST_TABLES_DIR / 'tactical_role_mapping.csv'}")


def label_mapping_from_players(players: pd.DataFrame) -> pd.DataFrame:
    return (
        players[["final_archetype_id", "final_manual_label", "label_status"]]
        .drop_duplicates()
        .sort_values("final_archetype_id")
        .reset_index(drop=True)
    )


def build_gk_summary(gk_archetypes: pd.DataFrame) -> pd.DataFrame:
    if gk_archetypes.empty or "final_gk_label" not in gk_archetypes.columns:
        return pd.DataFrame(columns=["final_gk_label"])
    return gk_archetypes[["final_gk_label"]].drop_duplicates()


def build_available_squads(
    labeled_players: pd.DataFrame,
    role_mapping: pd.DataFrame,
    template_with_gk: pd.DataFrame,
    gk_archetypes: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    squads = {}
    outfield_template = template_with_gk[template_with_gk["role_group"] != "goalkeeper"].copy()
    specs = [
        ("starting_xi", "target_player_count_11", "available_data_candidate_starting_xi_with_gk.csv"),
        ("core_15", "target_player_count_15", "available_data_candidate_core_15_with_gk.csv"),
        ("squad_23", "target_player_count_23", "available_data_candidate_squad_23_with_gk.csv"),
    ]
    for name, count_column, filename in specs:
        outfield, _ = select_players_for_template(labeled_players, outfield_template, role_mapping, count_column, min_minutes=900)
        gk_count = int(template_with_gk.loc[template_with_gk["role_group"] == "goalkeeper", count_column].sum())
        gks, gk_status = select_available_goalkeepers(gk_archetypes, gk_count, min_minutes=450) if not gk_archetypes.empty else (pd.DataFrame(), {"unfilled": gk_count})
        squad = combine_squad_parts(outfield, gks)
        squad["selection"] = f"available_data_{name}_with_gk"
        squad.to_csv(LATEST_TABLES_DIR / filename, index=False)
        squads[name] = squad
    return squads


def build_recent_squads(template_with_gk: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if not CURRENT_MATCHES_PATH.exists() or not CURRENT_INPUT_PATH.exists():
        return {}
    matches = pd.read_csv(CURRENT_MATCHES_PATH)
    current_input = pd.read_csv(CURRENT_INPUT_PATH)
    outfield_template = template_with_gk[template_with_gk["role_group"] != "goalkeeper"].copy()
    squads = {}
    specs = [
        ("starting_xi", "target_player_count_11", "recent_candidate_starting_xi_with_gk.csv"),
        ("core_15", "target_player_count_15", "recent_candidate_core_15_with_gk.csv"),
        ("squad_23", "target_player_count_23", "recent_candidate_squad_23_with_gk.csv"),
    ]
    for name, count_column, filename in specs:
        outfield, _ = select_current_squad(matches, outfield_template, count_column, min_minutes=900)
        gk_count = int(template_with_gk.loc[template_with_gk["role_group"] == "goalkeeper", count_column].sum())
        gks, _ = select_recent_goalkeepers_from_current_input(current_input, gk_count, min_minutes=900)
        if outfield.empty and gks.empty:
            continue
        squad = combine_squad_parts(outfield, gks)
        squad["selection"] = f"recent_players_{name}_with_gk"
        squad.to_csv(LATEST_TABLES_DIR / filename, index=False)
        squads[name] = squad
    return squads


def combine_squad_parts(outfield: pd.DataFrame, goalkeepers: pd.DataFrame) -> pd.DataFrame:
    parts = [frame for frame in [outfield, goalkeepers] if frame is not None and not frame.empty]
    if not parts:
        return pd.DataFrame()
    squad = pd.concat(parts, ignore_index=True, sort=False)
    squad = squad.reset_index(drop=True)
    squad["selection_rank"] = range(1, len(squad) + 1)
    return squad


def expand_template_to_pseudo_squad(template: pd.DataFrame, count_column: str) -> pd.DataFrame:
    rows = []
    for _, row in template.iterrows():
        for idx in range(int(row[count_column])):
            rows.append(
                {
                    "player": f"{row['final_manual_label']} slot {idx + 1}",
                    "team": "template",
                    "final_manual_label": row["final_manual_label"],
                    "role_group": row["role_group"],
                }
            )
    return pd.DataFrame(rows)


def plot_fit_scores(scores: pd.DataFrame, path: Path) -> None:
    plot_df = scores.copy()
    plot_df["label"] = plot_df["squad"] + "\n" + plot_df["formation"]
    plot_df = plot_df.sort_values(["squad", "fit_score"], ascending=[True, False])
    fig, axis = plt.subplots(figsize=(12, 6))
    axis.bar(range(len(plot_df)), plot_df["fit_score"], color="#4c78a8")
    axis.set_xticks(range(len(plot_df)))
    axis.set_xticklabels(plot_df["label"], rotation=45, ha="right", fontsize=7)
    axis.set_ylabel("Fit score")
    axis.set_title("Formation Fit Score Comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_best_role_balance(assignments: pd.DataFrame, scores: pd.DataFrame, path: Path) -> None:
    best = scores.sort_values("fit_score", ascending=False).iloc[0]
    subset = assignments[(assignments["squad"] == best["squad"]) & (assignments["formation"] == best["formation"])]
    counts = subset["slot_role"].value_counts().sort_index()
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.bar(counts.index, counts.values, color="#59a14f")
    axis.set_ylabel("Slots")
    axis.set_title(f"Best Formation Role Balance: {best['squad']} {best['formation']}")
    axis.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_reports(
    scores: pd.DataFrame,
    assignments: pd.DataFrame,
    gk_archetypes: pd.DataFrame,
    available_squads: dict[str, pd.DataFrame],
    recent_squads: dict[str, pd.DataFrame],
) -> None:
    summary = formation_summary(scores)
    best_lines = "\n".join(
        f"- {row['squad']}: best {row['best_formation']} ({row['best_fit_score']}), "
        f"second {row['second_best_formation']} ({row['second_best_fit_score']})"
        for _, row in summary.iterrows()
    )
    role_lines = best_role_lines(summary, assignments)
    gk_lines = "No goalkeeper archetypes available."
    if not gk_archetypes.empty:
        gk_lines = "\n".join(
            f"- {label}: {(gk_archetypes['final_gk_label'] == label).sum()} rows"
            for label in sorted(gk_archetypes["final_gk_label"].dropna().unique())
        )
    report = f"""# Tactical Formation Fit Report

## Formation Fit Summary

{best_lines}

## Role Fit Drivers

{role_lines}

## Goalkeeper Integration

Available-data squads and recent-player squads include explicit goalkeeper slots when eligible goalkeeper data exists.

Adding a goalkeeper slot changes the squad construction from the Phase 4.1 outfield-only selections to 10 outfielders plus 1 goalkeeper in the XI, 13 outfielders plus 2 goalkeepers in the core 15, and 20 outfielders plus 3 goalkeepers in the 23-player squad.

Goalkeeper archetypes:

{gk_lines}

## Method

Each formation defines 11 role slots. Frozen outfield archetypes and goalkeeper labels are mapped to tactical roles. A fit score rewards direct role coverage and applies a small penalty for same-role-group fallback assignments.

## Limitations

- This is role-balance fit, not a coach model.
- Formation fit does not use opponent, coach, injuries, tactical instructions, or match context.
- Recent-player squads are based on 2024-25 FBref aggregate data and must not be described as truly current.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")

    extension = f"""# Goalkeeper And Tactics Extension Report

## Goalkeeper Data

Goalkeeper features use Wyscout public all-competition player features. Shot-stopping data such as saves, shots against, save percentage, and clean sheets is unavailable in the processed feature table and was not invented.

## Goalkeeper Archetypes

{gk_lines}

## Tactical Fit

Formation fit maps archetypes into role slots for 4-3-3, 4-2-3-1, 4-4-2, 3-4-3, 3-5-2, and 4-1-4-1. It is an interpretability layer over squad composition.

## Coach Placeholder

Coach tactical profiles are prepared as a future sourced-data extension only. They are not used in modelling.

## Claims

The extension can describe which formations fit the archetype mix best. It cannot claim causal tactical superiority or coach fit without sourced tactical data.
"""
    EXTENSION_REPORT_PATH.write_text(extension, encoding="utf-8")


def best_role_lines(summary: pd.DataFrame, assignments: pd.DataFrame) -> str:
    lines = []
    for _, row in summary.iterrows():
        subset = assignments[(assignments["squad"] == row["squad"]) & (assignments["formation"] == row["best_formation"])]
        strong = sorted(set(subset.loc[subset["assignment_type"] != "unfilled", "slot_role"]))
        weak = row["weak_or_missing_roles"] if str(row["weak_or_missing_roles"]).strip() else "none"
        labels = sorted(set(subset.loc[subset["assignment_type"] != "unfilled", "archetype_label"]))
        label_text = "; ".join(labels[:8])
        lines.append(
            f"- {row['squad']} {row['best_formation']}: strong roles {', '.join(strong)}; "
            f"weak/missing roles {weak}; main assigned archetypes {label_text}."
        )
    return "\n".join(lines)


def copy_reports() -> None:
    (LATEST_REPORTS_DIR / REPORT_PATH.name).write_text(REPORT_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    (LATEST_REPORTS_DIR / EXTENSION_REPORT_PATH.name).write_text(EXTENSION_REPORT_PATH.read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
