from __future__ import annotations

import shutil
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from src.config import DOCS_DIR, OUTPUTS_DIR, PROJECT_ROOT


REPORT_READY_DIR = OUTPUTS_DIR / "report_ready"
REPORT_READY_FIGURES_DIR = REPORT_READY_DIR / "figures"
REPORT_READY_TABLES_DIR = REPORT_READY_DIR / "tables"
REPORT_READY_LATEX_DIR = REPORT_READY_DIR / "latex_tables"
REPORT_READY_CAPTIONS_DIR = REPORT_READY_DIR / "captions"
REPORT_READY_MANIFEST_DIR = REPORT_READY_DIR / "manifest"
REPORT_READY_DOCS_DIR = DOCS_DIR / "report_ready"

ROLE_COLORS = {
    "attacker": "#d95f02",
    "midfielder": "#1b9e77",
    "defender": "#386cb0",
    "goalkeeper": "#7570b3",
    "appendix": "#7f7f7f",
    "future_work": "#8c564b",
    "main": "#4c78a8",
}


def prepare_report_ready_dirs(archive_existing: bool = False) -> Path | None:
    archive_path = None
    if archive_existing and REPORT_READY_DIR.exists():
        archive_root = OUTPUTS_DIR / "archive"
        archive_root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_path = archive_root / f"report_ready_{timestamp}"
        shutil.move(str(REPORT_READY_DIR), str(archive_path))
    for path in [
        REPORT_READY_FIGURES_DIR,
        REPORT_READY_TABLES_DIR,
        REPORT_READY_LATEX_DIR,
        REPORT_READY_CAPTIONS_DIR,
        REPORT_READY_MANIFEST_DIR,
        REPORT_READY_DOCS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
    return archive_path


def set_report_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (8, 5),
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_report_figure(fig: plt.Figure, filename_stem: str) -> tuple[Path, Path]:
    REPORT_READY_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = REPORT_READY_FIGURES_DIR / f"{filename_stem}.png"
    pdf_path = REPORT_READY_FIGURES_DIR / f"{filename_stem}.pdf"
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def wrap_label(value: object, width: int = 22) -> str:
    return "\n".join(textwrap.wrap(str(value).replace("_", " "), width=width, break_long_words=False))


def clean_feature_label(value: object) -> str:
    text = str(value).replace("minutes_share_", "").replace("share_", "").replace("_", " ")
    replacements = {
        "points per match": "points/match",
        "rank percentile": "rank pct.",
        "possession progressor": "possession progressor",
        "archetype diversity shannon": "archetype diversity",
    }
    return replacements.get(text, text)


def short_archetype_label(label: object, width: int = 20) -> str:
    return wrap_label(label, width=width)


def role_color(role: object) -> str:
    return ROLE_COLORS.get(str(role).lower(), ROLE_COLORS["appendix"])


def add_figure_note(fig: plt.Figure, note: str) -> None:
    fig.text(0.01, 0.01, note, ha="left", va="bottom", fontsize=8, color="#555555")
