from __future__ import annotations

import re
import textwrap
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import DOCS_DIR, OUTPUTS_DIR, PROJECT_ROOT


MAIN_CLEAN_FIGURES_DIR = OUTPUTS_DIR / "deliverables" / "main_report" / "figures_clean"
PRESENTATION_CLEAN_FIGURES_DIR = OUTPUTS_DIR / "deliverables" / "presentation" / "figures_clean"
MAIN_TABLES_DIR = OUTPUTS_DIR / "deliverables" / "main_report" / "tables"
MAIN_LATEX_DIR = OUTPUTS_DIR / "deliverables" / "main_report" / "latex_tables"
DELIVERABLES_MANIFEST = OUTPUTS_DIR / "deliverables" / "manifests" / "deliverables_manifest.csv"
DELIVERABLES_DOCS_DIR = DOCS_DIR / "deliverables"

ROLE_COLORS = {
    "attacker": "#d95f02",
    "midfielder": "#1b9e77",
    "defender": "#386cb0",
    "goalkeeper": "#7570b3",
}


def prepare_clean_plot_dirs() -> None:
    for path in [
        MAIN_CLEAN_FIGURES_DIR,
        PRESENTATION_CLEAN_FIGURES_DIR,
        MAIN_TABLES_DIR,
        MAIN_LATEX_DIR,
        DELIVERABLES_DOCS_DIR,
        DELIVERABLES_MANIFEST.parent,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def set_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def decode_escaped_unicode(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    if "\\u" not in text and "\\x" not in text:
        return text
    try:
        return text.encode("utf-8").decode("unicode_escape")
    except UnicodeDecodeError:
        return text


def normalize_name(value: object) -> str:
    text = decode_escaped_unicode(value).lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def wrap_label(value: object, width: int = 22) -> str:
    return "\n".join(textwrap.wrap(decode_escaped_unicode(value), width=width, break_long_words=False))


def role_color(role: object) -> str:
    return ROLE_COLORS.get(str(role).lower(), "#777777")


def save_clean_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{stem}.png", output_dir / f"{stem}.pdf"]
    fig.tight_layout()
    fig.savefig(paths[0], dpi=300, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def add_note(fig: plt.Figure, note: str) -> None:
    fig.text(0.01, 0.01, note, ha="left", va="bottom", fontsize=8, color="#555555")


def manifest_rows(paths: list[Path], source_path: Path | str, category: str, recommended_use: str, description: str, caveat: str) -> list[dict[str, str]]:
    return [
        {
            "asset_path": rel(path),
            "asset_type": path.suffix.lower().lstrip("."),
            "source_path": rel(Path(source_path)) if isinstance(source_path, (str, Path)) and str(source_path) else "",
            "destination_path": rel(path),
            "category": category,
            "recommended_use": recommended_use,
            "caption_or_description": description,
            "caveat": caveat,
        }
        for path in paths
    ]


def append_to_manifest(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    prepare_clean_plot_dirs()
    existing = pd.read_csv(DELIVERABLES_MANIFEST) if DELIVERABLES_MANIFEST.exists() else pd.DataFrame()
    combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True, sort=False)
    if {"destination_path", "category"}.issubset(combined.columns):
        combined = combined.drop_duplicates(["destination_path", "category"], keep="last")
    combined.to_csv(DELIVERABLES_MANIFEST, index=False)


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / path)


def maybe_read(path: str | Path) -> pd.DataFrame:
    target = PROJECT_ROOT / path
    if not target.exists():
        return pd.DataFrame()
    return pd.read_csv(target)
