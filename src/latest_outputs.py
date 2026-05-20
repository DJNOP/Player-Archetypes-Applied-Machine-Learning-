from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import OUTPUTS_DIR, PROJECT_ROOT


LATEST_DIR = OUTPUTS_DIR / "latest"
LATEST_FIGURES_DIR = LATEST_DIR / "figures"
LATEST_TABLES_DIR = LATEST_DIR / "tables"
LATEST_REPORTS_DIR = LATEST_DIR / "reports"
LATEST_PRESENTATION_DIR = LATEST_DIR / "presentation"
LATEST_MANIFESTS_DIR = LATEST_DIR / "manifests"
LATEST_MANIFEST = LATEST_MANIFESTS_DIR / "latest_curated_manifest.csv"


def latest_dirs() -> list[Path]:
    return [
        LATEST_DIR,
        LATEST_FIGURES_DIR,
        LATEST_TABLES_DIR,
        LATEST_REPORTS_DIR,
        LATEST_PRESENTATION_DIR,
        LATEST_MANIFESTS_DIR,
    ]


def ensure_latest_dirs() -> None:
    for path in latest_dirs():
        path.mkdir(parents=True, exist_ok=True)


def archive_existing_latest() -> Path | None:
    if not LATEST_DIR.exists():
        return None
    archive_root = OUTPUTS_DIR / "archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = archive_root / f"latest_pre_curated_{timestamp}"
    shutil.move(str(LATEST_DIR), str(target))
    return target


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def manifest_row(
    source_path: Path | str,
    destination_path: Path,
    asset_type: str,
    category: str,
    recommended_use: str,
    description: str,
    caveat: str = "",
) -> dict[str, str]:
    source = Path(source_path) if str(source_path) else Path()
    return {
        "asset_path": rel(destination_path),
        "asset_type": asset_type,
        "source_path": rel(source) if str(source_path) else "",
        "destination_path": rel(destination_path),
        "category": category,
        "recommended_use": recommended_use,
        "caption_or_description": description,
        "caveat": caveat,
    }


def append_latest_manifest(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    ensure_latest_dirs()
    existing = pd.read_csv(LATEST_MANIFEST) if LATEST_MANIFEST.exists() else pd.DataFrame()
    combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True, sort=False)
    if {"destination_path", "category"}.issubset(combined.columns):
        combined = combined.drop_duplicates(["destination_path", "category"], keep="last")
    combined.to_csv(LATEST_MANIFEST, index=False)


def copy_asset(
    source_path: Path,
    destination_dir: Path,
    category: str,
    recommended_use: str,
    description: str,
    caveat: str = "",
    destination_name: str | None = None,
) -> dict[str, str] | None:
    if not source_path.exists():
        return None
    ensure_latest_dirs()
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / (destination_name or source_path.name)
    shutil.copy2(source_path, destination)
    return manifest_row(
        source_path,
        destination,
        destination.suffix.lower().lstrip(".") or "file",
        category,
        recommended_use,
        description,
        caveat,
    )


def save_latest_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    ensure_latest_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def figure_manifest_rows(
    paths: list[Path],
    source_path: Path | str,
    category: str,
    recommended_use: str,
    description: str,
    caveat: str = "",
) -> list[dict[str, str]]:
    return [
        manifest_row(
            source_path,
            path,
            path.suffix.lower().lstrip("."),
            category,
            recommended_use,
            description,
            caveat,
        )
        for path in paths
    ]


def write_latest_readme() -> None:
    ensure_latest_dirs()
    text = """# Latest Curated Outputs

`outputs/latest/` is the everyday folder for the current approved project assets.

- `figures/`: best current report figures and support visuals.
- `tables/`: key report tables and snapshot-label registries.
- `reports/`: short notes and report-ready guidance.
- `presentation/`: high-readability slide figures.
- `manifests/`: source-to-destination manifest for curated assets.

Use the named-player, team-season, and data-overview visuals here first. Older
experimental branch folders are useful for debugging or appendix detail, but are
not the default place to look when writing the report or presentation.
"""
    (LATEST_DIR / "README_LATEST.md").write_text(text, encoding="utf-8")

