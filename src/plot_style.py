from __future__ import annotations

import math
import shutil
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import OUTPUTS_DIR, PROJECT_ROOT


FINAL_PLOTS_DIR = OUTPUTS_DIR / "final_plots"
FINAL_PNG_DIR = FINAL_PLOTS_DIR / "png"
FINAL_PDF_DIR = FINAL_PLOTS_DIR / "pdf"
FINAL_SVG_DIR = FINAL_PLOTS_DIR / "svg"
FINAL_PRESENTATION_DIR = FINAL_PLOTS_DIR / "presentation"
FINAL_ARCHIVE_DIR = FINAL_PLOTS_DIR / "archive"
FINAL_MANIFEST = FINAL_PLOTS_DIR / "manifest.csv"

ROLE_COLORS = {
    "attacker": "#D55E00",
    "midfielder": "#009E73",
    "defender": "#0072B2",
    "goalkeeper": "#CC79A7",
    "appendix": "#6F6F6F",
}

PALETTE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "grey": "#6F6F6F",
    "black": "#222222",
}

SLIDE_SIZE = (13.333, 7.5)
REPORT_SIZE = (9.2, 5.8)


def prepare_final_plot_dirs(archive_existing: bool = True) -> Path | None:
    archive_path = None
    FINAL_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    if archive_existing:
        existing = [path for path in FINAL_PLOTS_DIR.iterdir() if path.name != "archive"]
        if existing:
            FINAL_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_path = FINAL_ARCHIVE_DIR / f"final_plots_{timestamp}"
            archive_path.mkdir(parents=True, exist_ok=True)
            for path in existing:
                shutil.move(str(path), str(archive_path / path.name))
    for path in [FINAL_PNG_DIR, FINAL_PDF_DIR, FINAL_SVG_DIR, FINAL_PRESENTATION_DIR, FINAL_ARCHIVE_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    return archive_path


def set_project_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.dpi": 130,
            "savefig.dpi": 320,
            "font.size": 12,
            "axes.titlesize": 18,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def role_color(role: object) -> str:
    return ROLE_COLORS.get(str(role).lower(), ROLE_COLORS["appendix"])


def wrap_text(value: object, width: int = 24) -> str:
    return "\n".join(textwrap.wrap(str(value).replace("_", " "), width=width, break_long_words=False))


def short_feature_label(value: object) -> str:
    text = str(value).replace("minutes_share_", "").replace("share_", "").replace("_", " ")
    replacements = {
        "possession progressor": "possession progressor",
        "archetype diversity shannon": "archetype diversity",
        "points per match": "points/match",
        "defensive possession midfielder": "defensive possession mid",
        "high volume possession progressor": "possession progressor",
        "crossing chance creation fullback": "crossing creator FB",
        "secure possession centre back": "secure possession CB",
        "creative shooting forward": "creative shooting FW",
        "shot heavy central finisher": "central finisher",
    }
    return replacements.get(text, text)


def add_title(ax: plt.Axes, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", fontweight="bold", pad=16)
    if subtitle:
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, ha="left", va="bottom", fontsize=11, color="#555555")


def add_footnote(fig: plt.Figure, note: str) -> None:
    fig.text(0.012, 0.012, note, ha="left", va="bottom", fontsize=9, color="#555555")


def save_final_figure(fig: plt.Figure, stem: str, copy_to_presentation: bool = True, save_svg: bool = True) -> dict[str, Path]:
    FINAL_PNG_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_PDF_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_SVG_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "png": FINAL_PNG_DIR / f"{stem}.png",
        "pdf": FINAL_PDF_DIR / f"{stem}.pdf",
    }
    fig.tight_layout()
    fig.savefig(paths["png"], dpi=320, bbox_inches="tight")
    fig.savefig(paths["pdf"], bbox_inches="tight")
    if save_svg:
        paths["svg"] = FINAL_SVG_DIR / f"{stem}.svg"
        fig.savefig(paths["svg"], bbox_inches="tight")
    if copy_to_presentation:
        presentation = FINAL_PRESENTATION_DIR / f"{stem}.png"
        shutil.copy2(paths["png"], presentation)
        paths["presentation_png"] = presentation
    plt.close(fig)
    return paths


def count_overlaps(texts: list[plt.Text], fig: plt.Figure) -> int:
    if len(texts) < 2:
        return 0
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer=renderer).expanded(1.05, 1.12) for text in texts if text.get_visible()]
    overlaps = 0
    for i, box_a in enumerate(boxes):
        for box_b in boxes[i + 1 :]:
            if box_a.overlaps(box_b):
                overlaps += 1
    return overlaps


def repel_annotations(
    ax: plt.Axes,
    points: pd.DataFrame,
    x_col: str,
    y_col: str,
    label_col: str,
    fontsize: int = 9,
    max_iter: int = 120,
) -> tuple[list[plt.Annotation], dict[str, object]]:
    offsets = [(8, 8), (10, -12), (-44, 10), (-46, -14), (12, 18), (-58, 18), (14, -22), (-70, -4)]
    texts: list[plt.Annotation] = []
    for idx, (_, row) in enumerate(points.iterrows()):
        dx, dy = offsets[idx % len(offsets)]
        annotation = ax.annotate(
            str(row[label_col]),
            (row[x_col], row[y_col]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=fontsize,
            color="#222222",
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7, alpha=0.8),
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82),
            zorder=8,
        )
        texts.append(annotation)

    fig = ax.figure
    before = count_overlaps(texts, fig)
    strategy = "fallback_offset_repulsion"
    try:
        from adjustText import adjust_text  # type: ignore

        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7, alpha=0.8))
        strategy = "adjustText"
    except Exception:
        for _ in range(max_iter):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            boxes = [text.get_window_extent(renderer=renderer).expanded(1.05, 1.12) for text in texts]
            changed = False
            for i, box_a in enumerate(boxes):
                for j in range(i + 1, len(boxes)):
                    box_b = boxes[j]
                    if not box_a.overlaps(box_b):
                        continue
                    center_a = box_a.get_points().mean(axis=0)
                    center_b = box_b.get_points().mean(axis=0)
                    direction = center_a - center_b
                    norm = math.hypot(direction[0], direction[1]) or 1.0
                    shift_x = 3.5 * direction[0] / norm
                    shift_y = 3.5 * direction[1] / norm
                    pos_i = texts[i].get_position()
                    pos_j = texts[j].get_position()
                    texts[i].set_position((pos_i[0] + shift_x, pos_i[1] + shift_y))
                    texts[j].set_position((pos_j[0] - shift_x, pos_j[1] - shift_y))
                    changed = True
            if not changed:
                break
    after = count_overlaps(texts, fig)
    return texts, {"label_strategy": strategy, "label_count": len(texts), "overlap_pairs_before": before, "overlap_pairs_after": after}


def write_manifest(rows: list[dict[str, object]]) -> None:
    FINAL_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FINAL_MANIFEST, index=False)


def manifest_entry(stem: str, source_script: str, title: str, intended_use: str, description: str, caveat: str = "") -> dict[str, object]:
    return {
        "filename": f"{stem}.png",
        "png_path": (FINAL_PNG_DIR / f"{stem}.png").relative_to(PROJECT_ROOT).as_posix(),
        "pdf_path": (FINAL_PDF_DIR / f"{stem}.pdf").relative_to(PROJECT_ROOT).as_posix(),
        "svg_path": (FINAL_SVG_DIR / f"{stem}.svg").relative_to(PROJECT_ROOT).as_posix(),
        "presentation_path": (FINAL_PRESENTATION_DIR / f"{stem}.png").relative_to(PROJECT_ROOT).as_posix(),
        "source_script": source_script,
        "plot_title": title,
        "intended_use": intended_use,
        "short_description": description,
        "caveat": caveat,
    }

