import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import audit_and_cleanup_src_modules  # noqa: E402


def main() -> None:
    manifest = audit_and_cleanup_src_modules()
    moved = int(manifest["moved"].sum()) if not manifest.empty else 0
    print(f"Source module audit complete. Modules moved: {moved}.")


if __name__ == "__main__":
    main()
