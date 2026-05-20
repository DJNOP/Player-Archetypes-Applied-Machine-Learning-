import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import ensure_cleanup_dirs, write_inventory, write_repo_policy  # noqa: E402


def main() -> None:
    ensure_cleanup_dirs()
    inventory = write_inventory()
    write_repo_policy()
    print(f"Pre-GitHub inventory written with {len(inventory)} rows.")


if __name__ == "__main__":
    main()
