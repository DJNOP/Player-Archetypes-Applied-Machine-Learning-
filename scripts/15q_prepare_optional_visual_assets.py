from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.labeling_helpers import normalize_name  # noqa: E402
from src.latest_outputs import LATEST_TABLES_DIR, append_latest_manifest, ensure_latest_dirs, manifest_row  # noqa: E402


ASSET_ROOT = PROJECT_ROOT / "data" / "external" / "visual_assets"
PLAYER_DIR = ASSET_ROOT / "player_headshots"
TEAM_DIR = ASSET_ROOT / "team_icons"
REGISTRY_OUT = LATEST_TABLES_DIR / "visual_asset_registry.csv"
DOC_OUT = PROJECT_ROOT / "docs" / "deliverables" / "OPTIONAL_VISUAL_ASSETS.md"


def scan_assets(folder: Path, asset_type: str) -> list[dict[str, str]]:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    allowed = {".png", ".jpg", ".jpeg", ".webp", ".svg"}
    for path in sorted(folder.glob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        rows.append(
            {
                "asset_type": asset_type,
                "asset_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "asset_stem": path.stem,
                "normalized_key": normalize_name(path.stem),
                "file_extension": path.suffix.lower(),
                "usable_for_plots": True,
                "license_note": "local asset supplied by user; verify license before report use",
            }
        )
    return rows


def write_doc(registry: pd.DataFrame) -> None:
    DOC_OUT.parent.mkdir(parents=True, exist_ok=True)
    if registry.empty:
        status = "No local player headshots or team icons were found, so plots fall back to text labels, team names, and role-coloured markers."
    else:
        status = f"{len(registry)} local visual assets were detected. Use them only if their licenses are known and appropriate."
    text = f"""# Optional Visual Assets

Safe local asset convention:

- Player headshots: `data/external/visual_assets/player_headshots/`
- Team icons: `data/external/visual_assets/team_icons/`

{status}

Do not scrape or auto-download web images for this project. If you add assets,
use clear filenames such as `lionel_messi.png` or `manchester_city.png`, keep a
license/source note separately, then rerun:

```bash
python scripts/15q_prepare_optional_visual_assets.py
python scripts/15m_create_named_player_report_plots.py
```

The current fallback is deliberate: text labels and coloured markers are safe,
clear, and reproducible.
"""
    DOC_OUT.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_latest_dirs()
    rows = scan_assets(PLAYER_DIR, "player_headshot") + scan_assets(TEAM_DIR, "team_icon")
    registry = pd.DataFrame(rows)
    if registry.empty:
        registry = pd.DataFrame(
            columns=[
                "asset_type",
                "asset_path",
                "asset_stem",
                "normalized_key",
                "file_extension",
                "usable_for_plots",
                "license_note",
            ]
        )
    registry.to_csv(REGISTRY_OUT, index=False)
    write_doc(registry)
    append_latest_manifest(
        [
            manifest_row(
                ASSET_ROOT,
                REGISTRY_OUT,
                "csv",
                "asset_registry",
                "Registry of optional local visual assets for plots.",
                "No web scraping or unlicensed image use.",
            ),
            manifest_row(
                DOC_OUT,
                DOC_OUT,
                "md",
                "documentation",
                "Safe convention for optional player/team image assets.",
                "Only local user-supplied/licensed assets should be used.",
            ),
        ]
    )
    print(f"Optional visual asset registry created. Assets found: {len(rows)}.")


if __name__ == "__main__":
    main()

