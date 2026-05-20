import sys
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.final_plot_cleanup import (  # noqa: E402
    MAIN_CLEAN_FIGURES_DIR,
    PRESENTATION_CLEAN_FIGURES_DIR,
    add_note,
    append_to_manifest,
    decode_escaped_unicode,
    manifest_rows,
    normalize_name,
    prepare_clean_plot_dirs,
    role_color,
    save_clean_figure,
    set_clean_style,
    wrap_label,
)


PLAYER_PATH = PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv"
REP_PATH = PROJECT_ROOT / "outputs" / "more_data_and_visuals" / "tables" / "archetype_representative_players.csv"
NAMED_META = PROJECT_ROOT / "outputs" / "deliverables" / "presentation" / "figures_clean" / "slide_named_player_archetype_pca_metadata.csv"
REP_META = PROJECT_ROOT / "outputs" / "deliverables" / "presentation" / "figures_clean" / "slide_representative_archetypes_pca_metadata.csv"

FAMOUS_PLAYER_QUERIES = [
    ("Messi", ["messi"]),
    ("Ronaldo", ["cristiano", "ronaldo"]),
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
]


def decoded_players() -> pd.DataFrame:
    players = pd.read_csv(PLAYER_PATH)
    for column in ["fullName", "shortName", "team_name", "final_manual_label"]:
        if column in players.columns:
            players[f"{column}_clean"] = players[column].map(decode_escaped_unicode)
    players["name_search"] = players["fullName_clean"].map(normalize_name) + " " + players["shortName_clean"].map(normalize_name)
    return players


def scatter_players(ax, players: pd.DataFrame, alpha: float = 0.14, size: int = 12) -> None:
    for role, group in players.groupby("role_group"):
        ax.scatter(group["pca_1"], group["pca_2"], s=size, alpha=alpha, color=role_color(role), label=str(role).title(), linewidths=0)


def report_method_plot(players: pd.DataFrame) -> list[Path]:
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    scatter_players(ax, players, alpha=0.16, size=10)
    centres = players.groupby(["final_manual_label_clean", "role_group"], as_index=False)[["pca_1", "pca_2"]].mean()
    centres = centres.sort_values(["role_group", "final_manual_label_clean"]).reset_index(drop=True)
    for idx, row in centres.iterrows():
        ax.text(
            row["pca_1"],
            row["pca_2"],
            str(idx + 1),
            ha="center",
            va="center",
            fontsize=8,
            bbox=dict(boxstyle="circle,pad=0.22", fc="white", ec=role_color(row["role_group"]), lw=1.0),
        )
    legend_text = "\n".join(f"{idx + 1}. {label}" for idx, label in enumerate(centres["final_manual_label_clean"]))
    ax.text(1.02, 1.0, legend_text, transform=ax.transAxes, va="top", fontsize=6.2)
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("Frozen archetype embedding overview", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False)
    add_note(fig, "PCA is only a 2D summary; numbered centres refer to the compact legend.")
    return save_clean_figure(fig, MAIN_CLEAN_FIGURES_DIR, "fig03_archetype_embedding_clean")


def find_famous(players: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for requested, parts in FAMOUS_PLAYER_QUERIES:
        mask = pd.Series(True, index=players.index)
        for part in parts:
            pattern = rf"(?<![a-z0-9]){re.escape(part)}(?![a-z0-9])"
            mask &= players["name_search"].str.contains(pattern, na=False, regex=True)
        matches = players[mask].copy()
        if matches.empty:
            rows.append({"requested_player": requested, "found": False})
            continue
        # Choose the highest-minute snapshot for presentation.
        row = matches.sort_values("minutes", ascending=False).iloc[0].to_dict()
        row["requested_player"] = requested
        row["found"] = True
        rows.append(row)
    selected = pd.DataFrame(rows)
    found = selected[selected["found"].eq(True)].copy()
    if len(found) > 15:
        found = found.sort_values("minutes", ascending=False).head(15)
    missing = selected[selected["found"].eq(False)]
    return pd.concat([found, missing], ignore_index=True, sort=False)


def named_player_plot(players: pd.DataFrame) -> tuple[list[Path], pd.DataFrame]:
    selected = find_famous(players)
    found = selected[selected["found"].eq(True)].copy()
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    scatter_players(ax, players, alpha=0.09, size=9)
    if not found.empty:
        ax.scatter(found["pca_1"], found["pca_2"], s=50, color="#222222", edgecolor="white", linewidth=0.8, zorder=5)
        offsets = [(6, 6), (6, -10), (-34, 8), (-34, -12), (8, 14), (-42, 14)]
        for idx, row in found.reset_index(drop=True).iterrows():
            dx, dy = offsets[idx % len(offsets)]
            ax.annotate(
                row["requested_player"],
                (row["pca_1"], row["pca_2"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8,
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5),
            )
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("Named-player archetype map", loc="left", fontweight="bold")
    add_note(fig, "Famous players are selected labels only; PCA does not show the full feature space.")
    paths = save_clean_figure(fig, PRESENTATION_CLEAN_FIGURES_DIR, "slide_named_player_archetype_pca")
    selected[[
        "requested_player",
        "found",
        "fullName_clean",
        "shortName_clean",
        "team_name_clean",
        "competition",
        "final_manual_label_clean",
        "role_group",
        "minutes",
        "pca_1",
        "pca_2",
    ]].to_csv(NAMED_META, index=False)
    return paths, selected


def representative_plot(players: pd.DataFrame) -> tuple[list[Path], pd.DataFrame]:
    if REP_PATH.exists():
        reps = pd.read_csv(REP_PATH)
        for column in ["final_manual_label", "representative_player", "fullName", "team_name"]:
            if column in reps.columns:
                reps[f"{column}_clean"] = reps[column].map(decode_escaped_unicode)
    else:
        centres = players.groupby(["final_manual_label_clean", "role_group"], as_index=False)[["pca_1", "pca_2"]].mean()
        candidates = []
        for _, centre in centres.iterrows():
            group = players[players["final_manual_label_clean"].eq(centre["final_manual_label_clean"])].copy()
            group["dist"] = ((group["pca_1"] - centre["pca_1"]) ** 2 + (group["pca_2"] - centre["pca_2"]) ** 2) ** 0.5
            best = group.sort_values("dist").iloc[0]
            candidates.append(
                {
                    "final_manual_label_clean": centre["final_manual_label_clean"],
                    "role_group": centre["role_group"],
                    "representative_player_clean": best["shortName_clean"],
                    "fullName_clean": best["fullName_clean"],
                    "team_name_clean": best["team_name_clean"],
                    "competition": best["competition"],
                    "minutes": best["minutes"],
                    "pca_1": best["pca_1"],
                    "pca_2": best["pca_2"],
                }
            )
        reps = pd.DataFrame(candidates)
    reps = reps.rename(columns={"final_manual_label": "final_manual_label_raw"})
    if "final_manual_label_clean" not in reps.columns:
        reps["final_manual_label_clean"] = reps.get("final_manual_label_raw", "").map(decode_escaped_unicode)
    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    scatter_players(ax, players, alpha=0.06, size=8)
    ax.scatter(reps["pca_1"], reps["pca_2"], s=45, color=[role_color(r) for r in reps["role_group"]], edgecolor="white", linewidth=0.8)
    for _, row in reps.iterrows():
        ax.annotate(
            wrap_label(row["final_manual_label_clean"], 18),
            (row["pca_1"], row["pca_2"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=6.5,
        )
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("Representative player per archetype", loc="left", fontweight="bold")
    add_note(fig, "One representative snapshot per frozen archetype, chosen near the archetype centre.")
    paths = save_clean_figure(fig, PRESENTATION_CLEAN_FIGURES_DIR, "slide_representative_archetypes_pca")
    reps.to_csv(REP_META, index=False)
    return paths, reps


def main() -> None:
    prepare_clean_plot_dirs()
    set_clean_style()
    players = decoded_players()
    report_paths = report_method_plot(players)
    named_paths, selected = named_player_plot(players)
    rep_paths, reps = representative_plot(players)
    rows = []
    rows += manifest_rows(
        report_paths,
        PLAYER_PATH,
        "main_report_clean",
        "Replace old fig03 in final report",
        "Cleaner numbered-centre PCA overview with compact legend.",
        "PCA is a 2D summary, not the full clustering space.",
    )
    rows += manifest_rows(
        named_paths + [NAMED_META],
        PLAYER_PATH,
        "presentation_clean",
        "Use in presentation",
        "Named-player PCA map with a small label set.",
        "Selected famous labels only; not all players are labelled.",
    )
    rows += manifest_rows(
        rep_paths + [REP_META],
        PLAYER_PATH,
        "presentation_clean",
        "Use in presentation or backup",
        "Representative archetype PCA map.",
        "Labels describe frozen archetype representatives, not player quality.",
    )
    append_to_manifest(rows)
    print(f"Saved embedding clean plots. Famous labels found: {int(selected['found'].fillna(False).sum())}; representatives: {len(reps)}")


if __name__ == "__main__":
    main()
