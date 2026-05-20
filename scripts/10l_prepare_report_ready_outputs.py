import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.report_style import (  # noqa: E402
    REPORT_READY_CAPTIONS_DIR,
    REPORT_READY_DOCS_DIR,
    REPORT_READY_FIGURES_DIR,
    REPORT_READY_LATEX_DIR,
    REPORT_READY_MANIFEST_DIR,
    REPORT_READY_TABLES_DIR,
    prepare_report_ready_dirs,
)


def main() -> None:
    archive_path = prepare_report_ready_dirs(archive_existing=True)
    if archive_path:
        print(f"Archived existing report_ready folder to {archive_path}")
    print("Prepared report-ready output folders:")
    for path in [
        REPORT_READY_FIGURES_DIR,
        REPORT_READY_TABLES_DIR,
        REPORT_READY_LATEX_DIR,
        REPORT_READY_CAPTIONS_DIR,
        REPORT_READY_MANIFEST_DIR,
        REPORT_READY_DOCS_DIR,
    ]:
        print(f"- {path}")


if __name__ == "__main__":
    main()
