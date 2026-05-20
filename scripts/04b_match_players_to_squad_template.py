import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, LATEST_FIGURES_DIR, LATEST_REPORTS_DIR, LATEST_TABLES_DIR, WYSCOUT_PROCESSED_DATA_DIR  # noqa: E402
from src.player_matching import build_candidate_summary, select_players_for_template  # noqa: E402


PLAYERS_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_labeled_wyscout.csv"
BALANCED_TEMPLATE_PATH = LATEST_TABLES_DIR / "squad_template_balanced.csv"
MODEL_TEMPLATE_PATH = LATEST_TABLES_DIR / "squad_template_model_informed.csv"
TOP_TEMPLATE_PATH = LATEST_TABLES_DIR / "squad_template_top_quartile.csv"
ROLE_MAPPING_PATH = LATEST_TABLES_DIR / "archetype_squad_role_mapping.csv"
TOP_BOTTOM_PATH = LATEST_TABLES_DIR / "top_bottom_archetype_comparison.csv"
STABILITY_PATH = LATEST_TABLES_DIR / "team_success_feature_importance_stability.csv"
REPORT_PATH = DOCS_DIR / "SQUAD_CONSTRUCTION_REPORT.md"
MIN_MINUTES = 900


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    players = read_required_csv(PLAYERS_PATH)
    balanced_template = read_required_csv(BALANCED_TEMPLATE_PATH)
    model_template = read_required_csv(MODEL_TEMPLATE_PATH)
    top_template = read_required_csv(TOP_TEMPLATE_PATH)
    role_mapping = read_required_csv(ROLE_MAPPING_PATH)
    top_bottom = read_optional_csv(TOP_BOTTOM_PATH)
    stability = read_optional_csv(STABILITY_PATH)

    selections = {}
    fill_summaries = {}
    for name, count_column, output_name in [
        ("available_data_starting_xi", "target_player_count_11", "available_data_candidate_starting_xi.csv"),
        ("available_data_core_15", "target_player_count_15", "available_data_candidate_core_15.csv"),
        ("available_data_squad_23", "target_player_count_23", "available_data_candidate_squad_23.csv"),
    ]:
        selection, fill = select_players_for_template(
            players=players,
            template=balanced_template,
            role_mapping=role_mapping,
            count_column=count_column,
            min_minutes=MIN_MINUTES,
        )
        selection.insert(1, "selection", name)
        selection.insert(2, "template_used", "balanced_success_template")
        selection.to_csv(LATEST_TABLES_DIR / output_name, index=False)
        selections[name] = selection
        fill["selection"] = name
        fill_summaries[name] = fill

    fill_summary = pd.concat(fill_summaries.values(), ignore_index=True)
    fill_summary.to_csv(LATEST_TABLES_DIR / "available_data_candidate_fill_summary.csv", index=False)
    candidate_summary = build_candidate_summary(selections)
    candidate_summary.to_csv(LATEST_TABLES_DIR / "available_data_candidate_squad_summary.csv", index=False)

    plot_candidate_xi_archetypes(
        selections["available_data_starting_xi"],
        LATEST_FIGURES_DIR / "available_data_candidate_xi_archetypes.png",
    )
    write_report(
        top_template=top_template,
        model_template=model_template,
        balanced_template=balanced_template,
        role_mapping=role_mapping,
        selections=selections,
        fill_summary=fill_summary,
        candidate_summary=candidate_summary,
        top_bottom=top_bottom,
        stability=stability,
    )
    (LATEST_REPORTS_DIR / REPORT_PATH.name).write_text(REPORT_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    xi = selections["available_data_starting_xi"]
    squad = selections["available_data_squad_23"]
    unfilled = int(fill_summary["unfilled_players"].sum())

    print("Available-data candidate squads built.\n")
    print(f"Candidate source: {PLAYERS_PATH}")
    print(f"Minimum minutes: {MIN_MINUTES}")
    print("Starting XI:")
    for _, row in xi.iterrows():
        print(f"- {row['player']} ({row['team']}, {row['final_manual_label']})")
    print(f"23-player squad size: {len(squad)}")
    print(f"Unfilled requested slots: {unfilled}")
    print(f"Report: {REPORT_PATH}")


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input: {path}")
    return pd.read_csv(path)


def read_optional_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def plot_candidate_xi_archetypes(selection: pd.DataFrame, path: Path) -> None:
    counts = selection["final_manual_label"].value_counts().sort_values()
    fig, axis = plt.subplots(figsize=(9, 6))
    axis.barh(counts.index, counts.values, color="#4c78a8")
    axis.set_xlabel("Selected players")
    axis.set_title("Available-Data Candidate XI by Archetype")
    axis.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(
    top_template: pd.DataFrame,
    model_template: pd.DataFrame,
    balanced_template: pd.DataFrame,
    role_mapping: pd.DataFrame,
    selections: dict[str, pd.DataFrame],
    fill_summary: pd.DataFrame,
    candidate_summary: pd.DataFrame,
    top_bottom: pd.DataFrame | None,
    stability: pd.DataFrame | None,
) -> None:
    top_archetypes = format_template_top(model_template, n=8)
    top_quartile = format_template_top(top_template, n=8)
    balanced_roles = format_role_balance(balanced_template)
    stable = format_stable_features(stability)
    underrepresented = format_underrepresented(top_bottom)
    xi = format_selection(selections["available_data_starting_xi"])
    squad_summary = format_squad_summary(candidate_summary)
    fill_notes = format_fill_summary(fill_summary)

    report = f"""# Squad Construction Report

## Scope

Phase 4.1 translates the frozen Wyscout archetypes and Phase 3 team-success associations into exploratory squad templates. This is not causal proof, not an objectively best possible football team, and not a betting or gambling model.

The selected players are available-data historical Wyscout candidates, not a current world dream team.

## Successful-Team Archetype Mix

The top-quartile empirical template averages minute-weighted archetype shares among domestic teams in the top quartile by `points_per_match`.

Largest top-quartile template shares:

{top_quartile}

## Model-Informed Template

The model-informed template starts from the top-quartile template and gently emphasizes Phase 3.2 signals such as possession fullbacks, possession progressors, crossing chance-creation fullbacks, and secure possession centre backs. It avoids hard optimization.

Largest model-informed template shares:

{top_archetypes}

Stable Phase 3.2 importance features:

{stable}

## Balanced Football Template

The balanced template keeps the successful-team shape but enforces a plausible squad role balance before player matching.

{balanced_roles}

## Underrepresented Archetypes

Archetypes or groups with lower top-quartile representation than bottom-quartile representation:

{underrepresented}

## Available-Data Candidate XI

The candidate XI is selected from `data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv` with a default minimum of {MIN_MINUTES} minutes.

{xi}

## Candidate 23-Player Squad Summary

{squad_summary}

Fill status:

{fill_notes}

## Limitations

- Association, not causal proof.
- Archetype labels are human interpretations of unsupervised Wyscout clusters.
- Wyscout public data is historical/open data, not a documented current-player feed.
- The Phase 3 team sample is small.
- Player matching scores are within-archetype heuristics using minutes reliability and role-relevant features.
- Goals and assists are not used as the sole selection basis.
- Team construction also depends on tactics, coaching, injuries, chemistry, and availability.

## What Is Needed For True Current-Player Matching

A documented current player-feature dataset is still needed. The adapter in `data/external/current_players/current_player_input_template.csv` defines the expected columns for a later current-player matching phase. FBref 2024-25 can provide recent validation or candidate evidence, but it should not be called current unless the source date and coverage are documented.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def format_template_top(template: pd.DataFrame, n: int = 8) -> str:
    rows = template.sort_values("target_minutes_share", ascending=False).head(n)
    return "\n".join(
        f"- `{row['final_manual_label']}`: {row['target_minutes_share']:.3f} "
        f"({int(row['target_player_count_23'])} of 23)"
        for _, row in rows.iterrows()
    )


def format_role_balance(template: pd.DataFrame) -> str:
    rows = (
        template.groupby("role_group")
        .agg(target_minutes_share=("target_minutes_share", "sum"), target_player_count_23=("target_player_count_23", "sum"))
        .reset_index()
        .sort_values("role_group")
    )
    return "\n".join(
        f"- {row['role_group']}: target share {row['target_minutes_share']:.3f}, "
        f"{int(row['target_player_count_23'])} of 23"
        for _, row in rows.iterrows()
    )


def format_stable_features(stability: pd.DataFrame | None, n: int = 6) -> str:
    if stability is None or stability.empty:
        return "- Stability table not available."
    rows = stability.head(n)
    return "\n".join(
        f"- `{row['feature']}`: top-10 rate {float(row['top_10_rate']):.2f}, "
        f"mean importance {float(row['importance_mean']):.3f}"
        for _, row in rows.iterrows()
    )


def format_underrepresented(top_bottom: pd.DataFrame | None, n: int = 8) -> str:
    if top_bottom is None or top_bottom.empty:
        return "- Top/bottom comparison table not available."
    rows = (
        top_bottom.drop_duplicates("feature")
        .assign(top_minus_bottom=lambda df: pd.to_numeric(df["top_minus_bottom"], errors="coerce"))
        .sort_values("top_minus_bottom")
        .head(n)
    )
    return "\n".join(
        f"- `{row['feature']}`: top-minus-bottom {row['top_minus_bottom']:.3f}"
        for _, row in rows.iterrows()
    )


def format_selection(selection: pd.DataFrame) -> str:
    return "\n".join(
        f"- {row['player']} | {row['team']} | {row['competition']} | `{row['final_manual_label']}` | "
        f"score {row['player_score_within_archetype']:.3f}"
        for _, row in selection.iterrows()
    )


def format_squad_summary(candidate_summary: pd.DataFrame) -> str:
    rows = candidate_summary[candidate_summary["selection"] == "available_data_squad_23"]
    if rows.empty:
        return "- Candidate squad summary not available."
    return "\n".join(
        f"- {row['role_group']}: {int(row['players'])} players, avg score {row['avg_score']:.3f}, "
        f"avg minutes {row['avg_minutes']:.1f}"
        for _, row in rows.iterrows()
    )


def format_fill_summary(fill_summary: pd.DataFrame) -> str:
    rows = (
        fill_summary.groupby("selection")
        .agg(requested=("requested_players", "sum"), selected=("selected_players", "sum"), unfilled=("unfilled_players", "sum"))
        .reset_index()
    )
    return "\n".join(
        f"- {row['selection']}: requested {int(row['requested'])}, selected {int(row['selected'])}, "
        f"unfilled {int(row['unfilled'])}"
        for _, row in rows.iterrows()
    )


if __name__ == "__main__":
    main()
