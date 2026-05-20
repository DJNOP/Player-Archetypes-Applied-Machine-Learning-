import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import apply_output_physical_cleanup  # noqa: E402


def main() -> None:
    manifest = apply_output_physical_cleanup()
    moved = int(manifest["moved"].sum()) if not manifest.empty else 0
    print(f"Output cleanup complete. Folders moved: {moved}.")


if __name__ == "__main__":
    main()
