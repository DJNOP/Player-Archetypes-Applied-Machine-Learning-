from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.final_plot_cleanup import add_note, role_color, set_clean_style, wrap_label  # noqa: E402
from src.labeling_helpers import add_player_snapshot_labels, decode_escaped_unicode, normalize_name  # noqa: E402
from src.latest_outputs import (  # noqa: E402
    LATEST_FIGURES_DIR,
    LATEST_PRESENTATION_DIR,
    LATEST_REPORTS_DIR,
    LATEST_TABLES_DIR,
    append_latest_manifest,
    ensure_latest_dirs,
    figure_manifest_rows,
    manifest_row,
    save_latest_figure,
)


PLAYER_SOURCE = PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv"
META_OUT = LATEST_TABLES_DIR / "named_player_report_plot_metadata.csv"
NOTES_OUT = LATEST_REPORTS_DIR / "NAMED_PLAYER_PLOT_NOTES.md"
PLAYER_ASSET_DIR = PROJECT_ROOT / "data" / "external" / "visual_assets" / "player_headshots"
TEAM_ASSET_DIR = PROJECT_ROOT / "data" / "external" / "visual_assets" / "team_icons"

FAMOUS_QUERIES = [
    ("Messi", ["messi"]),
    ("Cristiano Ronaldo", ["cristiano", "ronaldo"]),
    ("De Bruyne", ["de", "bruyne"]),
    ("Kane", ["kane"]),
    ("Rodri", ["rodri"]),
    ("Salah", ["salah"]),
    ("Dani Alves", ["dani", "alves"]),
    ("Vertonghen", ["vertonghen"]),
    ("Robben", ["robben"]),
    ("Chiesa", ["chiesa"]),
    ("Sterling", ["sterling"]),
    ("Lewandowski", ["lewandowski"]),
    ("Mbappé", ["mbappe"]),
    ("Modrić", ["modric"]),
]

PRESENTATION_KEEP = {"Messi", "Cristiano Ronaldo", "De Bruyne", "Kane", "Rodri", "Salah", "Lewandowski", "Mbappé"}


def load_players() -> pd.DataFrame:
    players = pd.read_csv(PLAYER_SOURCE)
    players = add_player_snapshot_labels(players)
    for col in ["fullName", "shortName", "team_name", "final_manual_label"]:
        if col in players.columns:
            players[f"{col}_clean"] = players[col].map(decode_escaped_unicode)
    players["name_search"] = players["fullName_clean"].map(normalize_name) + " " + players["shortName_clean"].map(normalize_name)
    return players


def find_named_players(players: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for requested, parts in FAMOUS_QUERIES:
        mask = pd.Series(True, index=players.index)
        for part in parts:
            pattern = rf"(?<![a-z0-9]){re.escape(part)}(?![a-z0-9])"
            mask &= players["name_search"].str.contains(pattern, na=False, regex=True)
        matches = players[mask].copy()
        if matches.empty:
            rows.append({"requested_player": requested, "found": False})
            continue
        row = matches.sort_values("minutes", ascending=False).iloc[0].to_dict()
        row["requested_player"] = requested
        row["found"] = True
        rows.append(row)
    selected = pd.DataFrame(rows)
    return selected


def scatter_background(ax: plt.Axes, players: pd.DataFrame) -> None:
    for role, group in players.groupby("role_group"):
        ax.scatter(group["pca_1"], group["pca_2"], s=9, alpha=0.08, color=role_color(role), label=str(role).title(), linewidths=0)


def add_archetype_centres(ax: plt.Axes, players: pd.DataFrame) -> None:
    centres = players.groupby(["final_manual_label_clean", "role_group"], as_index=False)[["pca_1", "pca_2"]].mean()
    for _, row in centres.iterrows():
        ax.scatter(row["pca_1"], row["pca_2"], s=55, color="white", edgecolor=role_color(row["role_group"]), linewidth=1.2, zorder=3)


def annotate_players(ax: plt.Axes, selected: pd.DataFrame, presentation: bool = False) -> None:
    found = selected[selected["found"].eq(True)].copy()
    if presentation:
        found = found[found["requested_player"].isin(PRESENTATION_KEEP)].copy()
    found = found.sort_values("minutes", ascending=False).head(15 if not presentation else 8)
    ax.scatter(found["pca_1"], found["pca_2"], s=52 if presentation else 42, color="#222222", edgecolor="white", linewidth=0.8, zorder=5)
    offsets = [(8, 8), (8, -12), (-44, 8), (-46, -12), (10, 16), (-56, 16), (12, -20)]
    for idx, (_, row) in enumerate(found.iterrows()):
        dx, dy = offsets[idx % len(offsets)]
        label = row["requested_player"] if presentation else f"{row['requested_player']}\n{row['team_name_clean']}, {row['season_label']}"
        ax.annotate(
            label,
            (row["pca_1"], row["pca_2"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8 if presentation else 7,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5),
        )


def make_plot(players: pd.DataFrame, selected: pd.DataFrame, presentation: bool, stem: str, output_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(8.8 if presentation else 9.2, 6.2))
    scatter_background(ax, players)
    add_archetype_centres(ax, players)
    annotate_players(ax, selected, presentation=presentation)
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("Named-player archetype map" if presentation else "Frozen archetypes with named player snapshots", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False, ncol=2 if presentation else 1)
    add_note(fig, "Rows are player-team-competition snapshots. PCA is a 2D summary, not the full feature space.")
    return save_latest_figure(fig, output_dir, stem)


def local_visual_assets_available() -> bool:
    image_suffixes = {".png", ".jpg", ".jpeg", ".webp"}
    return any(path.suffix.lower() in image_suffixes for path in PLAYER_ASSET_DIR.glob("*") if path.is_file()) or any(
        path.suffix.lower() in image_suffixes for path in TEAM_ASSET_DIR.glob("*") if path.is_file()
    )


def write_notes(selected: pd.DataFrame, icons_used: bool) -> None:
    found = selected[selected["found"].eq(True)].copy()
    lines = [
        "# Named Player Plot Notes",
        "",
        "The named-player plots label selected player-team-competition snapshots, not whole-career player identities.",
        "",
        "## Labelled snapshots",
        "",
    ]
    for _, row in found.iterrows():
        lines.append(f"- {row['requested_player']}: {row['player_snapshot_label']} -> {row['final_manual_label_clean']}.")
    missing = selected[selected["found"].eq(False)]["requested_player"].dropna().tolist()
    if missing:
        lines += ["", "## Not found", "", "- " + ", ".join(missing)]
    lines += [
        "",
        "## Visual assets",
        "",
        (
            "Local headshot/team-icon assets were detected and can be used in future plot variants."
            if icons_used
            else "No safe local headshot or team-icon assets were found under `data/external/visual_assets/`; text labels and role-coloured markers were used instead."
        ),
        "",
        "No web image scraping was performed.",
    ]
    NOTES_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_latest_dirs()
    set_clean_style()
    players = load_players()
    selected = find_named_players(players)
    out_cols = [
        "requested_player",
        "found",
        "player_snapshot_label",
        "fullName_clean",
        "shortName_clean",
        "team_name_clean",
        "competition_label",
        "season_label",
        "role_group",
        "final_manual_label_clean",
        "minutes",
        "pca_1",
        "pca_2",
    ]
    selected[[col for col in out_cols if col in selected.columns]].to_csv(META_OUT, index=False)

    report_paths = make_plot(players, selected, False, "fig03_archetype_embedding_named_players", LATEST_FIGURES_DIR)
    slide_paths = make_plot(players, selected, True, "slide_named_player_archetype_pca", LATEST_PRESENTATION_DIR)
    icons_used = local_visual_assets_available()
    write_notes(selected, icons_used)

    rows = []
    rows += figure_manifest_rows(
        report_paths,
        PLAYER_SOURCE,
        "main_report",
        "Use as the intuitive archetype embedding figure",
        "Named-player archetype PCA with snapshot-specific labels.",
        "PCA is a 2D summary; labels are selected examples.",
    )
    rows += figure_manifest_rows(
        slide_paths,
        PLAYER_SOURCE,
        "presentation",
        "Use in slides",
        "Simplified named-player archetype PCA.",
        "Selected labels only.",
    )
    rows.append(
        manifest_row(
            PLAYER_SOURCE,
            META_OUT,
            "csv",
            "plot_metadata",
            "Metadata for named-player archetype plots.",
            "Rows are snapshots.",
        )
    )
    rows.append(
        manifest_row(
            NOTES_OUT,
            NOTES_OUT,
            "md",
            "report_note",
            "Named-player plot notes and asset fallback.",
            "No external images were scraped.",
        )
    )
    append_latest_manifest(rows)
    print(f"Named-player plots created. Labelled players found: {int(selected['found'].fillna(False).sum())}. Icons used: {icons_used}.")


if __name__ == "__main__":
    main()

