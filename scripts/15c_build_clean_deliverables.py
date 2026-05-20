import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.deliverables_cleanup import DELIVERABLES_DOCS_DIR, build_clean_deliverables  # noqa: E402
from src.value_data import markdown_table  # noqa: E402


def main() -> None:
    manifest = build_clean_deliverables()
    summary = manifest.groupby("category", dropna=False).size().reset_index(name="asset_count") if not manifest.empty else manifest
    report = "# Clean Deliverables Manifest Summary\n\n"
    report += markdown_table(summary)
    report += "\n\nThe manifest lives at `outputs/deliverables/manifests/deliverables_manifest.csv`.\n"
    (DELIVERABLES_DOCS_DIR / "CLEAN_DELIVERABLES_SUMMARY.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False) if not summary.empty else "No deliverable assets copied.")


if __name__ == "__main__":
    main()
