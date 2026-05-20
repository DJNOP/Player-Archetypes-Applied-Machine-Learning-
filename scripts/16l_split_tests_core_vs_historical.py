import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import split_tests_core_vs_historical  # noqa: E402


def main() -> None:
    manifest = split_tests_core_vs_historical()
    moved = int(manifest["moved"].sum()) if not manifest.empty else 0
    print(f"Test split complete. Historical tests moved: {moved}.")


if __name__ == "__main__":
    main()
