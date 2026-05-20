import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import (  # noqa: E402
    AUDIT_DOCS_DIR,
    AUDIT_FIGURES_DIR,
    AUDIT_REPORTS_DIR,
    AUDIT_TABLES_DIR,
    prepare_full_pipeline_audit_dirs,
)


def main() -> None:
    prepare_full_pipeline_audit_dirs()
    print("Prepared full pipeline audit folders:")
    for path in [AUDIT_TABLES_DIR, AUDIT_FIGURES_DIR, AUDIT_REPORTS_DIR, AUDIT_DOCS_DIR]:
        print(f"- {path}")


if __name__ == "__main__":
    main()
