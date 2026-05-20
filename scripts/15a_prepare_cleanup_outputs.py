import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.deliverables_cleanup import DELIVERABLES_DIR, DELIVERABLES_DOCS_DIR, prepare_deliverables_dirs  # noqa: E402


def main() -> None:
    archived = prepare_deliverables_dirs(archive_existing=True)
    note = f"Prepared `{DELIVERABLES_DIR.as_posix()}`."
    if archived:
        note += f"\n\nPrevious deliverables were archived to `{archived.as_posix()}`."
    (DELIVERABLES_DOCS_DIR / "DELIVERABLES_STRUCTURE.md").write_text(
        "# Deliverables Structure\n\n"
        + note
        + "\n\nThis folder is a clean copy package for report and presentation use. It does not replace stable model outputs.\n",
        encoding="utf-8",
    )
    print(note)


if __name__ == "__main__":
    main()
