import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import prepare_physical_cleanup  # noqa: E402


def main() -> None:
    report = prepare_physical_cleanup()
    print(f"Physical cleanup archive prepared with {len(report)} checks.")


if __name__ == "__main__":
    main()
