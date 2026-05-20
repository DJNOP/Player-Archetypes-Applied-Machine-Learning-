import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import audit_github_visible_structure, move_post_github_outdated_assets  # noqa: E402


def main() -> None:
    moved = move_post_github_outdated_assets()
    audit = audit_github_visible_structure()
    stale = int(audit["old_reference_count"].sum()) if not audit.empty else 0
    print(f"Moved outdated local entries: {int(moved['moved'].sum()) if not moved.empty else 0}.")
    print(f"GitHub visible structure audit written. Stale reference hits: {stale}.")


if __name__ == "__main__":
    main()
