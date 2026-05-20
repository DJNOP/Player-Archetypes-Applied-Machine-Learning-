import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.final_plot_cleanup import (  # noqa: E402
    MAIN_CLEAN_FIGURES_DIR,
    MAIN_LATEX_DIR,
    MAIN_TABLES_DIR,
    add_note,
    append_to_manifest,
    manifest_rows,
    prepare_clean_plot_dirs,
    save_clean_figure,
    set_clean_style,
    wrap_label,
)


SUMMARY_PATH = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "goalkeeper_archetype_summary.csv"
ZSCORE_CANDIDATES = [
    PROJECT_ROOT / "outputs" / "latest" / "tables" / "goalkeeper_archetype_feature_zscores.csv",
    PROJECT_ROOT / "outputs" / "archive" / "20260515_212451" / "tables" / "goalkeeper_archetype_feature_zscores.csv",
]
OUT_TABLE = MAIN_TABLES_DIR / "table_goalkeeper_archetypes_clean.csv"
OUT_LATEX = MAIN_LATEX_DIR / "table_goalkeeper_archetypes_clean.tex"


def load_zscores() -> pd.DataFrame:
    for path in ZSCORE_CANDIDATES:
        if path.exists():
            return pd.read_csv(path)
    return pd.DataFrame()


def build_clean_table(summary: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "GK archetype": summary["final_gk_label"],
            "Count": summary["players"],
            "Avg minutes": summary["avg_minutes"].round(0).astype(int),
            "Key distribution features": summary["top_features"],
            "Limitation": "Distribution-focused only; public data lacks shot-stopping quality.",
        }
    )
    return out


def plot_gk(summary: pd.DataFrame, zscores: pd.DataFrame) -> list[Path]:
    if zscores.empty:
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        plot = summary.sort_values("players")
        ax.barh(plot["final_gk_label"], plot["players"], color="#7570b3")
        ax.set_xlabel("Goalkeepers")
        ax.set_title("Goalkeeper archetypes", loc="left", fontweight="bold")
        add_note(fig, "Counts only; feature-z-score table unavailable.")
        return save_clean_figure(fig, MAIN_CLEAN_FIGURES_DIR, "fig10_goalkeeper_archetypes_clean")
    key_features = [
        "passes_per90",
        "completed_passes_per90",
        "long_pass_share",
        "pass_completion",
        "duels_per90",
        "duel_success_rate",
    ]
    available = [f for f in key_features if f in set(zscores["feature"])]
    if not available:
        available = list(zscores["feature"].drop_duplicates().head(8))
    plot = zscores[zscores["feature"].isin(available)].copy()
    matrix = plot.pivot(index="final_gk_label", columns="feature", values="z_score").fillna(0)
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels([wrap_label(label, 24) for label in matrix.index])
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels([wrap_label(col.replace("_", " "), 12) for col in matrix.columns], rotation=35, ha="right")
    ax.set_title("Goalkeeper distribution feature differences", loc="left", fontweight="bold")
    fig.colorbar(image, ax=ax, shrink=0.78, label="z-score")
    add_note(fig, "GK archetypes are distribution profiles; public data does not include shot-stopping quality.")
    return save_clean_figure(fig, MAIN_CLEAN_FIGURES_DIR, "fig10_goalkeeper_archetypes_clean")


def main() -> None:
    prepare_clean_plot_dirs()
    set_clean_style()
    summary = pd.read_csv(SUMMARY_PATH)
    zscores = load_zscores()
    table = build_clean_table(summary)
    table.to_csv(OUT_TABLE, index=False)
    table.to_latex(OUT_LATEX, index=False, escape=True)
    paths = plot_gk(summary, zscores)
    append_to_manifest(
        manifest_rows(
            [OUT_TABLE, OUT_LATEX] + paths,
            SUMMARY_PATH,
            "main_report_clean",
            "Replace old fig10/count-only GK asset in final report",
            "Clean goalkeeper archetype table and feature-difference plot.",
            "Distribution-focused only; shot-stopping data is unavailable.",
        )
    )
    print(f"Saved clean goalkeeper table and plot for {len(table)} archetypes.")


if __name__ == "__main__":
    main()
