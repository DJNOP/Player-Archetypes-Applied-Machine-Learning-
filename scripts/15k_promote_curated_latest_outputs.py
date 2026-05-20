from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.latest_outputs import (  # noqa: E402
    LATEST_FIGURES_DIR,
    LATEST_MANIFEST,
    LATEST_PRESENTATION_DIR,
    LATEST_REPORTS_DIR,
    LATEST_TABLES_DIR,
    archive_existing_latest,
    copy_asset,
    ensure_latest_dirs,
    write_latest_readme,
)


DELIVERABLES = PROJECT_ROOT / "outputs" / "deliverables"
REPORT_READY = PROJECT_ROOT / "outputs" / "report_ready"
DOCS = PROJECT_ROOT / "docs"


def copy_group(items: list[tuple[Path, Path, str, str, str, str]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for source, destination_dir, category, use, description, caveat in items:
        row = copy_asset(source, destination_dir, category, use, description, caveat)
        if row:
            rows.append(row)
    return rows


def main() -> None:
    archived = archive_existing_latest()
    ensure_latest_dirs()
    rows: list[dict[str, str]] = []

    # Promote stable figures first; newer named/data-overview visuals are added by companion scripts.
    main_figures = [
        "fig02_archetype_feature_heatmap",
        "fig07_stable_feature_importance",
    ]
    clean_main_figures: list[str] = []
    for stem in main_figures:
        for suffix in [".png", ".pdf"]:
            rows.extend(
                copy_group(
                    [
                        (
                            DELIVERABLES / "main_report" / "figures" / f"{stem}{suffix}",
                            LATEST_FIGURES_DIR,
                            "main_report",
                            "Use in report",
                            f"Curated main-report figure: {stem}.",
                            "",
                        )
                    ]
                )
            )
    for stem in clean_main_figures:
        for suffix in [".png", ".pdf"]:
            rows.extend(
                copy_group(
                    [
                        (
                            DELIVERABLES / "main_report" / "figures_clean" / f"{stem}{suffix}",
                            LATEST_FIGURES_DIR,
                            "main_report_clean",
                            "Prefer this cleaned version",
                            f"Cleaned current version of {stem}.",
                            "Use instead of the older uncleaned plot.",
                        )
                    ]
                )
            )

    # Keep the representative-archetype slide as a useful backup.
    presentation_stems = [
        "slide_representative_archetypes_pca",
    ]
    for stem in presentation_stems:
        for suffix in [".png", ".pdf"]:
            rows.extend(
                copy_group(
                    [
                        (
                            DELIVERABLES / "presentation" / "figures_clean" / f"{stem}{suffix}",
                            LATEST_PRESENTATION_DIR,
                            "presentation",
                            "Use in slides",
                            f"Clean presentation figure: {stem}.",
                            "",
                        )
                    ]
                )
            )

    table_sources = list((DELIVERABLES / "main_report" / "tables").glob("table*.csv"))
    table_sources += [DELIVERABLES / "main_report" / "tables" / "table_goalkeeper_archetypes_clean.csv"]
    for source in sorted(set(table_sources)):
        rows.extend(
            copy_group(
                [
                    (
                        source,
                        LATEST_TABLES_DIR,
                        "main_report_table",
                        "Use in report",
                        f"Curated report table: {source.name}.",
                        "",
                    )
                ]
            )
        )

    report_docs = [
        DOCS / "PROJECT_NAVIGATION.md",
        DOCS / "WHAT_TO_USE_FOR_REPORT.md",
        DOCS / "WHAT_TO_USE_FOR_PRESENTATION.md",
        DOCS / "CLAIMS_AND_LIMITATIONS.md",
        DOCS / "FINAL_METHOD_DECISION.md",
        DOCS / "FINAL_PROJECT_SUMMARY.md",
        DOCS / "MAIN_RESULTS_VS_APPENDIX.md",
        DOCS / "REPORT_WRITING_CHECKLIST.md",
        DOCS / "deliverables" / "CLEAN_PLOT_SELECTION.md",
        DOCS / "deliverables" / "LATEST_OUTPUT_SELECTION.md",
    ]
    for source in report_docs:
        rows.extend(
            copy_group(
                [
                    (
                        source,
                        LATEST_REPORTS_DIR,
                        "report_guidance",
                        "Use for writing and navigation",
                        f"Curated guidance document: {source.name}.",
                        "",
                    )
                ]
            )
        )

    appendix_figures = [
        "appendix_figA2_action_value_xt_heatmap",
        "appendix_figA3_action_value_model_comparison",
        "appendix_figA11_enhanced_statsbomb_validation",
    ]
    for stem in appendix_figures:
        for suffix in [".png", ".pdf"]:
            rows.extend(
                copy_group(
                    [
                        (
                            REPORT_READY / "figures" / f"{stem}{suffix}",
                            LATEST_FIGURES_DIR,
                            "appendix_support",
                            "Use only in appendix/support",
                            f"Curated appendix support figure: {stem}.",
                            "Not part of the main method.",
                        )
                    ]
                )
            )

    if rows:
        manifest = pd.DataFrame(rows).drop_duplicates(["destination_path", "category"], keep="last")
        manifest.to_csv(LATEST_MANIFEST, index=False)
    else:
        pd.DataFrame(columns=["asset_path", "asset_type", "source_path", "destination_path", "category", "recommended_use", "caption_or_description", "caveat"]).to_csv(
            LATEST_MANIFEST, index=False
        )
    write_latest_readme()
    print(f"Curated outputs/latest created. Archived previous latest: {archived if archived else 'none'}. Assets: {len(rows)}")


if __name__ == "__main__":
    main()
