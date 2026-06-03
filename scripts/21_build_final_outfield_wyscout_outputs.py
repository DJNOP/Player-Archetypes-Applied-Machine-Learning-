from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.final_outfield_wyscout_plots import build_final_outfield_outputs  # noqa: E402


def main() -> None:
    result = build_final_outfield_outputs()
    print("Final outfield Wyscout outputs built.")
    print(f"Folder: {result['folder']}")
    print(f"Plots: {result['plots']}")
    print(f"Tables: {result['tables']}")
    print(f"Archived old visible final materials: {result['archive_dir']}")


if __name__ == "__main__":
    main()
