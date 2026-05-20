import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.deliverables_cleanup import DELIVERABLES_DOCS_DIR, PROJECT_AUDIT_DIR, apply_archive, archive_plan, prepare_deliverables_dirs  # noqa: E402
from src.value_data import markdown_table  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dry-run or apply archival of experimental output branches.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Only write an archive plan. This is the default.")
    group.add_argument("--apply", action="store_true", help="Move eligible experimental folders into outputs/archive/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_deliverables_dirs(archive_existing=False)
    plan = archive_plan()
    archived_to = apply_archive(plan, apply=args.apply)
    plan["requested_mode"] = "apply" if args.apply else "dry-run"
    plan["actual_archive_root"] = archived_to.as_posix() if archived_to else ""
    plan.to_csv(PROJECT_AUDIT_DIR / "archive_plan.csv", index=False)
    report = "# Archive Plan\n\n"
    if args.apply:
        report += f"Apply mode was requested. Archived folders root: `{archived_to}`.\n\n"
    else:
        report += "Dry-run mode only. No folders were moved.\n\n"
    report += markdown_table(plan, max_rows=80)
    (DELIVERABLES_DOCS_DIR / "ARCHIVE_PLAN.md").write_text(report, encoding="utf-8")
    print("Archive plan written.")
    print("Mode: apply" if args.apply else "Mode: dry-run; no folders moved.")


if __name__ == "__main__":
    main()
