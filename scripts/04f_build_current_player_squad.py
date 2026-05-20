import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_DIR, LATEST_FIGURES_DIR, LATEST_TABLES_DIR, PROCESSED_DATA_DIR  # noqa: E402
from src.current_player_matching import select_current_squad  # noqa: E402


CURRENT_PROCESSED_DIR = PROCESSED_DATA_DIR / "current_players"
MATCHES_PATH = CURRENT_PROCESSED_DIR / "current_players_archetype_matches.csv"
MODEL_TEMPLATE_PATH = LATEST_TABLES_DIR / "squad_template_model_informed.csv"
BALANCED_TEMPLATE_PATH = LATEST_TABLES_DIR / "squad_template_balanced.csv"
REPORT_PATH = DOCS_DIR / "CURRENT_PLAYER_MATCHING_REPORT.md"
MIN_MINUTES = 900


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    if not MATCHES_PATH.exists():
        print("Current-player squad selection not run because archetype matches are missing.\n")
        print(f"Expected matches file: {MATCHES_PATH}")
        append_report_status("Current-player squad selection was not run because no archetype match file exists.")
        return
    if not BALANCED_TEMPLATE_PATH.exists() or not MODEL_TEMPLATE_PATH.exists():
        print("Current-player squad selection not run because squad templates are missing.\n")
        print(f"Expected template: {BALANCED_TEMPLATE_PATH}")
        append_report_status("Current-player squad selection was not run because squad templates are missing.")
        return

    matches = pd.read_csv(MATCHES_PATH)
    balanced_template = pd.read_csv(BALANCED_TEMPLATE_PATH)

    selections = {}
    fill_tables = {}
    for name, count_column, output_name in [
        ("current_candidate_starting_xi", "target_player_count_11", "current_candidate_starting_xi.csv"),
        ("current_candidate_core_15", "target_player_count_15", "current_candidate_core_15.csv"),
        ("current_candidate_squad_23", "target_player_count_23", "current_candidate_squad_23.csv"),
    ]:
        selected, fill = select_current_squad(
            matches=matches,
            template=balanced_template,
            count_column=count_column,
            min_minutes=MIN_MINUTES,
        )
        if selected.empty:
            print(f"{name} was not produced: no eligible current players.")
            append_report_status(f"{name} was not produced because no eligible current players met min_minutes={MIN_MINUTES}.")
            return
        selected.insert(1, "selection", name)
        selected.insert(2, "template_used", "balanced_success_template")
        selected.to_csv(LATEST_TABLES_DIR / output_name, index=False)
        fill["selection"] = name
        selections[name] = selected
        fill_tables[name] = fill

    fill_summary = pd.concat(fill_tables.values(), ignore_index=True)
    fill_summary.to_csv(LATEST_TABLES_DIR / "current_candidate_fill_summary.csv", index=False)
    plot_xi_archetypes(selections["current_candidate_starting_xi"], LATEST_FIGURES_DIR / "current_candidate_xi_archetypes.png")
    plot_role_balance(selections["current_candidate_squad_23"], LATEST_FIGURES_DIR / "current_candidate_squad_role_balance.png")
    append_report_selection(selections, fill_summary)

    unfilled = int(fill_summary["unfilled_players"].sum())
    print("Current-player candidate squads built.\n")
    print(f"Starting XI rows: {len(selections['current_candidate_starting_xi'])}")
    print(f"Core 15 rows: {len(selections['current_candidate_core_15'])}")
    print(f"Squad 23 rows: {len(selections['current_candidate_squad_23'])}")
    print(f"Unfilled requested slots: {unfilled}")


def plot_xi_archetypes(selection: pd.DataFrame, path: Path) -> None:
    counts = selection["best_matching_archetype"].value_counts().sort_values()
    fig, axis = plt.subplots(figsize=(9, 6))
    axis.barh(counts.index, counts.values, color="#4c78a8")
    axis.set_xlabel("Selected players")
    axis.set_title("Current Candidate XI by Matched Archetype")
    axis.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_role_balance(selection: pd.DataFrame, path: Path) -> None:
    role_counts = selection["best_matching_archetype"].map(role_group_from_label).value_counts()
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.bar(role_counts.index, role_counts.values, color=["#4c78a8", "#59a14f", "#f28e2b"][: len(role_counts)])
    axis.set_ylabel("Selected players")
    axis.set_title("Current Candidate 23-Player Squad Role Balance")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def role_group_from_label(label: str) -> str:
    text = str(label).lower()
    if any(token in text for token in ["forward", "striker", "finisher"]):
        return "attacker"
    if any(token in text for token in ["midfielder", "progressor"]):
        return "midfielder"
    return "defender"


def append_report_status(message: str) -> None:
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else "# Current Player Matching Report\n"
    existing = strip_squad_section(existing)
    addition = f"\n## Squad Selection Status\n\n{message}\n"
    REPORT_PATH.write_text(existing + addition, encoding="utf-8")


def append_report_selection(selections: dict[str, pd.DataFrame], fill_summary: pd.DataFrame) -> None:
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else "# Current Player Matching Report\n"
    existing = strip_squad_section(existing)
    xi = selections["current_candidate_starting_xi"]
    lines = [
        "",
        "## Current Candidate Squad Selection",
        "",
        "Candidate squads were selected from archetype matches using the balanced success template. If the source status is `recent_not_current`, these are recent-player candidates rather than true current-player claims.",
        "",
        "Starting XI:",
        "",
    ]
    for _, row in xi.iterrows():
        lines.append(
            f"- {row['player']} | {row['team']} | `{row['best_matching_archetype']}` | "
            f"requested `{row.get('requested_archetype', '')}` | basis {row.get('selection_match_basis', '')} | "
            f"score {row['current_player_selection_score']:.3f}"
        )
    lines.extend(["", "Fill status:", ""])
    for selection, group in fill_summary.groupby("selection"):
        lines.append(
            f"- {selection}: requested {int(group['requested_players'].sum())}, "
            f"selected {int(group['selected_players'].sum())}, unfilled {int(group['unfilled_players'].sum())}"
        )
    REPORT_PATH.write_text(existing + "\n".join(lines) + "\n", encoding="utf-8")


def strip_squad_section(text: str) -> str:
    markers = ["\n## Current Candidate Squad Selection", "\n## Squad Selection Status"]
    cut_points = [text.find(marker) for marker in markers if text.find(marker) != -1]
    if not cut_points:
        return text.rstrip() + "\n"
    return text[: min(cut_points)].rstrip() + "\n"


if __name__ == "__main__":
    main()
