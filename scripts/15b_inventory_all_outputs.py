import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.deliverables_cleanup import DELIVERABLES_DOCS_DIR, PROJECT_AUDIT_DIR, inventory_output_folders, prepare_deliverables_dirs  # noqa: E402
from src.value_data import markdown_table  # noqa: E402


def main() -> None:
    prepare_deliverables_dirs(archive_existing=False)
    inventory = inventory_output_folders()
    inventory.to_csv(PROJECT_AUDIT_DIR / "output_folder_inventory.csv", index=False)
    report = "# Output Folder Inventory\n\n"
    report += "This inventory categorizes current `outputs/` folders and recommends whether each is kept, copied, reviewed, or archived later.\n\n"
    report += markdown_table(inventory, max_rows=80)
    (DELIVERABLES_DOCS_DIR / "OUTPUT_FOLDER_INVENTORY.md").write_text(report, encoding="utf-8")
    print(f"Inventoried {len(inventory)} output folders.")


if __name__ == "__main__":
    main()
