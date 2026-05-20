from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.final_plot_cleanup import add_note, role_color, set_clean_style, wrap_label  # noqa: E402
from src.labeling_helpers import add_player_snapshot_labels  # noqa: E402
from src.latest_outputs import (  # noqa: E402
    LATEST_FIGURES_DIR,
    LATEST_PRESENTATION_DIR,
    LATEST_TABLES_DIR,
    append_latest_manifest,
    ensure_latest_dirs,
    figure_manifest_rows,
    manifest_row,
    save_latest_figure,
)


PLAYER_SOURCE = PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv"
TEAM_SOURCE = PROJECT_ROOT / "data" / "processed" / "wyscout" / "team_archetype_composition_wyscout.csv"
GK_SOURCE = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "goalkeeper_archetype_summary.csv"
EVENTS_ZIP = PROJECT_ROOT / "data" / "external" / "wyscout" / "events.zip"
MATCHES_ZIP = PROJECT_ROOT / "data" / "external" / "wyscout" / "matches.zip"

DATA_OVERVIEW_OUT = LATEST_TABLES_DIR / "data_coverage_overview.csv"
FEATURE_FAMILY_OUT = LATEST_TABLES_DIR / "stable_feature_family_overview.csv"


def zip_json_count(path: Path) -> int | None:
    if not path.exists():
        return None
    total = 0
    try:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.endswith(".json"):
                    continue
                with archive.open(name) as handle:
                    total += len(json.load(handle))
        return total
    except Exception:
        return None


def load_core() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    players = add_player_snapshot_labels(pd.read_csv(PLAYER_SOURCE))
    teams = pd.read_csv(TEAM_SOURCE)
    gk = pd.read_csv(GK_SOURCE) if GK_SOURCE.exists() else pd.DataFrame()
    return players, teams, gk


def coverage_counts(players: pd.DataFrame, teams: pd.DataFrame, gk: pd.DataFrame) -> pd.DataFrame:
    events = zip_json_count(EVENTS_ZIP)
    matches = zip_json_count(MATCHES_ZIP)
    rows = [
        {"item": "Competitions", "count": int(players["competition"].nunique()), "note": "Wyscout competitions represented"},
        {"item": "Season labels", "count": int(players["season_label"].nunique()), "note": "Domestic 2017/18 plus international tournament snapshots"},
        {"item": "Matches", "count": matches if matches is not None else int(teams["matches_played"].sum() / 2), "note": "From Wyscout match cache if available"},
        {"item": "Raw events", "count": events if events is not None else pd.NA, "note": "From local Wyscout events zip if available"},
        {"item": "Outfield player snapshots", "count": len(players), "note": "Frozen archetype table rows"},
        {"item": "Goalkeeper snapshots", "count": int(gk["players"].sum()) if not gk.empty else pd.NA, "note": "GK extension rows"},
        {"item": "Team-season rows", "count": int(teams["team_id"].nunique()) if "team_id" in teams else len(teams), "note": "Teams with archetype composition"},
        {"item": "Frozen outfield archetypes", "count": int(players["final_manual_label"].nunique()), "note": "Main method"},
    ]
    return pd.DataFrame(rows)


def figure_data_coverage(counts: pd.DataFrame) -> list[Path]:
    plot = counts.dropna(subset=["count"]).copy()
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.barh(plot["item"], plot["count"].astype(float), color="#4c78a8")
    ax.set_xscale("log")
    ax.set_xlabel("Count (log scale)")
    ax.set_title("What the main Wyscout dataset contains", loc="left", fontweight="bold")
    for y, value in enumerate(plot["count"].astype(float)):
        ax.text(value * 1.08, y, f"{int(value):,}", va="center", fontsize=8)
    add_note(fig, "Rows are snapshots: player-team-competition for players, team-competition for teams.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig00_data_coverage_overview")


def figure_competition_coverage(players: pd.DataFrame) -> list[Path]:
    coverage = players.groupby(["competition_label", "season_label"], as_index=False).size()
    coverage["label"] = coverage["competition_label"] + " " + coverage["season_label"].astype(str)
    coverage = coverage.sort_values("size")
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.barh(coverage["label"], coverage["size"], color="#59a14f")
    ax.set_xlabel("Outfield player snapshots")
    ax.set_title("Competition and season coverage", loc="left", fontweight="bold")
    add_note(fig, "Season labels describe the snapshot context; they are not career-long player identities.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig00_competition_season_coverage")


def figure_role_distribution(players: pd.DataFrame, gk: pd.DataFrame) -> list[Path]:
    counts = players["role_group"].value_counts().rename_axis("role_group").reset_index(name="snapshots")
    if not gk.empty:
        counts = pd.concat([counts, pd.DataFrame([{"role_group": "goalkeeper", "snapshots": int(gk["players"].sum())}])], ignore_index=True)
    counts["role_group"] = counts["role_group"].str.lower()
    counts = counts.sort_values("snapshots")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.barh(counts["role_group"].str.title(), counts["snapshots"], color=[role_color(r) for r in counts["role_group"]])
    ax.set_xlabel("Player snapshots")
    ax.set_title("Role-group distribution", loc="left", fontweight="bold")
    for y, value in enumerate(counts["snapshots"]):
        ax.text(value + 8, y, f"{int(value):,}", va="center", fontsize=8)
    add_note(fig, "Goalkeepers are handled as a separate extension; main outfield clustering uses defenders, midfielders, and attackers.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig00_role_group_distribution")


def feature_family_table(players: pd.DataFrame) -> pd.DataFrame:
    metadata = {
        "row_key",
        "competition",
        "player_id",
        "wyId",
        "shortName",
        "fullName",
        "firstName",
        "middleName",
        "lastName",
        "team_id",
        "team_name",
        "team_official_name",
        "role_name",
        "role_group",
        "macro_role_group",
        "final_manual_label",
        "label_status",
        "pca_1",
        "pca_2",
    }
    numeric = [col for col in players.select_dtypes(include="number").columns if col not in metadata]
    families = []
    for col in numeric:
        lower = col.lower()
        if any(token in lower for token in ["shot", "goal", "xg", "assist", "key_pass", "creative"]):
            family = "attacking/creation"
        elif any(token in lower for token in ["pass", "cross", "long"]):
            family = "passing"
        elif any(token in lower for token in ["tackle", "interception", "clearance", "recover", "defensive", "ball_winning"]):
            family = "defending"
        elif any(token in lower for token in ["duel", "aerial"]):
            family = "duels/aerial"
        elif any(token in lower for token in ["dribble", "progress", "total_actions"]):
            family = "progression/activity"
        elif any(token in lower for token in ["height", "weight", "age"]):
            family = "physical/context"
        elif any(token in lower for token in ["cluster", "archetype", "team", "current"]):
            family = "model/context"
        else:
            family = "other stable features"
        families.append({"feature": col, "feature_family": family})
    table = pd.DataFrame(families)
    summary = table.groupby("feature_family", as_index=False).size().rename(columns={"size": "feature_count"}).sort_values("feature_count")
    table.to_csv(FEATURE_FAMILY_OUT, index=False)
    return summary


def figure_feature_family(players: pd.DataFrame) -> list[Path]:
    summary = feature_family_table(players)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.barh(summary["feature_family"], summary["feature_count"], color="#4c78a8")
    ax.set_xlabel("Feature columns")
    ax.set_title("Stable feature families", loc="left", fontweight="bold")
    for y, value in enumerate(summary["feature_count"]):
        ax.text(value + 0.3, y, str(int(value)), va="center", fontsize=8)
    add_note(fig, "Grouped by feature names for interpretability; not all features receive equal model weight.")
    return save_latest_figure(fig, LATEST_FIGURES_DIR, "fig00_feature_family_overview")


def draw_pipeline(stem: str, output_dir: Path, presentation: bool = False) -> list[Path]:
    steps = [
        ("Wyscout\nevents", "actions, teams,\nplayers"),
        ("Player\nfeatures", "per90 rates,\nratios"),
        ("Frozen\narchetypes", "18 outfield\nprofiles"),
        ("Team\ncomposition", "minutes-share\nfeatures"),
        ("Success\nmodel", "LOGO validation"),
        ("Squad/tactical\ninterpretation", "templates +\nrole slots"),
    ]
    fig, ax = plt.subplots(figsize=(11.8 if presentation else 10.5, 3.6))
    ax.axis("off")
    x_positions = [i for i in range(len(steps))]
    for i, ((title, subtitle), x) in enumerate(zip(steps, x_positions)):
        ax.text(
            x,
            0.58,
            title,
            ha="center",
            va="center",
            fontsize=12 if presentation else 10,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f3f6fb", ec="#4c78a8", lw=1.2),
        )
        ax.text(x, 0.23, subtitle, ha="center", va="center", fontsize=8, color="#555555")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 0.72, 0.58), xytext=(x + 0.28, 0.58), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))
    ax.set_xlim(-0.6, len(steps) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_title("Project workflow: data before model before interpretation", loc="left", fontweight="bold")
    add_note(fig, "Stable report uses frozen Wyscout archetypes; appendices validate and extend, but do not replace the main method.")
    return save_latest_figure(fig, output_dir, stem)


def slide_data_overview(counts: pd.DataFrame, players: pd.DataFrame) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    key = counts[counts["item"].isin(["Raw events", "Outfield player snapshots", "Team-season rows", "Frozen outfield archetypes"])].dropna(subset=["count"])
    axes[0].barh(key["item"], key["count"].astype(float), color="#4c78a8")
    axes[0].set_xscale("log")
    axes[0].set_title("Data scale", loc="left", fontweight="bold")
    role_counts = players["role_group"].value_counts().sort_values()
    axes[1].barh(role_counts.index.str.title(), role_counts.values, color=[role_color(r) for r in role_counts.index])
    axes[1].set_title("Outfield roles", loc="left", fontweight="bold")
    add_note(fig, "The modelling unit is a snapshot, not a career identity.")
    return save_latest_figure(fig, LATEST_PRESENTATION_DIR, "slide_data_overview")


def main() -> None:
    ensure_latest_dirs()
    set_clean_style()
    players, teams, gk = load_core()
    counts = coverage_counts(players, teams, gk)
    counts.to_csv(DATA_OVERVIEW_OUT, index=False)

    rows = []
    paths = []
    paths += figure_data_coverage(counts)
    paths += figure_competition_coverage(players)
    paths += figure_role_distribution(players, gk)
    paths += figure_feature_family(players)
    paths += draw_pipeline("fig01_pipeline_overview_v2", LATEST_FIGURES_DIR)
    paths += slide_data_overview(counts, players)
    paths += draw_pipeline("slide_pipeline_overview", LATEST_PRESENTATION_DIR, presentation=True)

    rows += figure_manifest_rows(paths[:10], PLAYER_SOURCE, "main_report", "Use in report", "Data overview and pipeline visuals.", "Counts are based on local processed/open Wyscout files.")
    rows += figure_manifest_rows(paths[10:], PLAYER_SOURCE, "presentation", "Use in slides", "Presentation data overview visuals.", "")
    rows.append(manifest_row(PLAYER_SOURCE, DATA_OVERVIEW_OUT, "csv", "support_table", "Data coverage counts for overview plots.", "Raw event count requires local Wyscout event zip."))
    rows.append(manifest_row(PLAYER_SOURCE, FEATURE_FAMILY_OUT, "csv", "support_table", "Feature family assignment for overview plot.", "Name-based feature grouping for explanation."))
    append_latest_manifest(rows)
    print("Data overview visuals created.")


if __name__ == "__main__":
    main()

