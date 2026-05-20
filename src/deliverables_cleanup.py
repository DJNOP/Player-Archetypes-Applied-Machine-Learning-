from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import DOCS_DIR, OUTPUTS_DIR, PROJECT_ROOT


DELIVERABLES_DIR = OUTPUTS_DIR / "deliverables"
DELIVERABLES_DOCS_DIR = DOCS_DIR / "deliverables"
MAIN_REPORT_DIR = DELIVERABLES_DIR / "main_report"
PRESENTATION_DIR = DELIVERABLES_DIR / "presentation"
APPENDIX_DIR = DELIVERABLES_DIR / "appendix"
PROJECT_AUDIT_DIR = DELIVERABLES_DIR / "project_audit"
MANIFESTS_DIR = DELIVERABLES_DIR / "manifests"

MAIN_REPORT_FIGURE_IDS = [
    "fig01_pipeline_overview",
    "fig02_archetype_feature_heatmap",
    "fig03_archetype_embedding_overview",
    "fig04_top_bottom_archetype_differences",
    "fig05_model_performance_vs_baseline",
    "fig06_predicted_vs_actual_team_success",
    "fig07_stable_feature_importance",
    "fig08_squad_template_comparison",
    "fig09_formation_fit_scores",
    "fig10_goalkeeper_archetypes",
]

PRESENTATION_FIGURE_IDS = [
    "appendix_figA10_named_player_pca_v3",
    "appendix_figA11_enhanced_statsbomb_validation",
    "appendix_figA9_role_taxonomy_map",
    "appendix_figA2_action_value_xt_heatmap",
    "appendix_figA3_action_value_model_comparison",
    "appendix_figA4_counterfactual_confidence",
    "fig01_pipeline_overview",
    "fig02_archetype_feature_heatmap",
    "fig03_archetype_embedding_overview",
    "fig05_model_performance_vs_baseline",
    "fig06_predicted_vs_actual_team_success",
]

APPENDIX_FIGURE_PREFIXES = [
    "appendix_figA1_",
    "appendix_figA2_",
    "appendix_figA3_",
    "appendix_figA4_",
    "appendix_figA5_",
    "appendix_figA6_",
    "appendix_figA7_",
    "appendix_figA8_",
    "appendix_figA9_",
    "appendix_figA10_",
    "appendix_figA11_",
]

MAIN_REPORT_DOCS = [
    "FINAL_PROJECT_SUMMARY.md",
    "FINAL_REPORT_OUTLINE.md",
    "CLAIMS_AND_LIMITATIONS.md",
    "FINAL_METHOD_DECISION.md",
    "FINAL_FIGURE_CAPTIONS.md",
    "MAIN_RESULTS_VS_APPENDIX.md",
    "FINAL_REPORT_CAVEAT_RECAP.md",
    "REPORT_WRITING_CHECKLIST.md",
]

EXPERIMENTAL_FOLDERS = [
    "deep_dive",
    "deep_dive_interpretation",
    "deep_feature_learning",
    "deep_feature_learning_v2",
    "deep_feature_learning_v3",
    "action_value_learning",
    "action_value_validation",
    "counterfactual_team_building",
    "counterfactual_team_building_v2",
    "more_data_and_visuals",
    "statsbomb_external_validation",
    "data_expansion_and_role_validation",
    "open_data_expansion",
    "statsbomb_overlap_improvement",
    "value_efficiency",
    "value_data_ingestion",
    "value_data_acquisition",
    "value_data_real_ingestion",
    "value_data_real_dataset_run",
]

PROTECTED_OUTPUT_FOLDERS = {"final_report", "report_ready", "deliverables", "archive"}


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def prepare_deliverables_dirs(archive_existing: bool = True) -> Path | None:
    archive_path = None
    if DELIVERABLES_DIR.exists() and archive_existing:
        archive_root = OUTPUTS_DIR / "archive"
        archive_root.mkdir(parents=True, exist_ok=True)
        archive_path = archive_root / f"deliverables_{timestamp()}"
        shutil.move(str(DELIVERABLES_DIR), str(archive_path))
    for path in [
        MAIN_REPORT_DIR / "figures",
        MAIN_REPORT_DIR / "tables",
        MAIN_REPORT_DIR / "latex_tables",
        MAIN_REPORT_DIR / "captions",
        MAIN_REPORT_DIR / "reports",
        PRESENTATION_DIR / "figures",
        PRESENTATION_DIR / "tables",
        APPENDIX_DIR / "figures",
        APPENDIX_DIR / "tables",
        APPENDIX_DIR / "reports",
        PROJECT_AUDIT_DIR,
        MANIFESTS_DIR,
        DELIVERABLES_DOCS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
    return archive_path


def folder_stats(path: Path) -> dict[str, object]:
    files = [file for file in path.rglob("*") if file.is_file()]
    newest = max(files, key=lambda file: file.stat().st_mtime) if files else None
    return {
        "file_count": len(files),
        "total_size_bytes": int(sum(file.stat().st_size for file in files)),
        "newest_modified_file": relative(newest) if newest else "",
    }


def categorize_output_folder(name: str) -> tuple[str, str, str]:
    if name == "archive":
        return "archive", "keep", "Already stores historical snapshots."
    if name == "final_report":
        return "main_report", "keep", "Stable final-report package; do not overwrite or archive."
    if name == "report_ready":
        return "report_ready", "copy", "Clean report-ready source assets."
    if name == "deliverables":
        return "main_report", "keep", "New clean deliverables package."
    if name in {"latest", "figures", "tables"}:
        return "raw_intermediate", "keep", "Legacy/shared outputs used for traceability."
    if name in {"full_pipeline_audit"}:
        return "audit", "copy_summary", "Audit outputs support project readiness."
    if name in EXPERIMENTAL_FOLDERS:
        return "experimental", "archive_after_review", "Experimental or appendix branch; selected assets copied before archiving."
    if "appendix" in name or "validation" in name:
        return "appendix", "copy_summary", "Appendix-oriented outputs."
    return "unknown", "review", "No automatic cleanup category assigned."


def inventory_output_folders() -> pd.DataFrame:
    rows = []
    for path in sorted([p for p in OUTPUTS_DIR.iterdir() if p.is_dir()]):
        category, recommendation, reason = categorize_output_folder(path.name)
        stats = folder_stats(path)
        rows.append(
            {
                "folder_path": relative(path),
                "file_count": stats["file_count"],
                "total_size_bytes": stats["total_size_bytes"],
                "newest_modified_file": stats["newest_modified_file"],
                "likely_phase_name": path.name,
                "category": category,
                "keep_copy_archive_recommendation": recommendation,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def _copy_file(source: Path, destination: Path, category: str, recommended_use: str, description: str, caveat: str) -> dict[str, str] | None:
    if not source.exists() or not source.is_file():
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {
        "asset_path": relative(destination),
        "asset_type": source.suffix.lower().lstrip(".") or "file",
        "source_path": relative(source),
        "destination_path": relative(destination),
        "category": category,
        "recommended_use": recommended_use,
        "caption_or_description": description,
        "caveat": caveat,
    }


def copy_pattern(source_dir: Path, destination_dir: Path, stems: list[str], category: str, recommended_use: str, description: str, caveat: str) -> list[dict[str, str]]:
    rows = []
    for stem in stems:
        for source in sorted(source_dir.glob(f"{stem}.*")):
            row = _copy_file(source, destination_dir / source.name, category, recommended_use, description, caveat)
            if row:
                rows.append(row)
    return rows


def build_clean_deliverables() -> pd.DataFrame:
    prepare_deliverables_dirs(archive_existing=False)
    manifest_rows: list[dict[str, str]] = []
    report_ready = OUTPUTS_DIR / "report_ready"
    final_report = OUTPUTS_DIR / "final_report"

    manifest_rows.extend(
        copy_pattern(
            report_ready / "figures",
            MAIN_REPORT_DIR / "figures",
            MAIN_REPORT_FIGURE_IDS,
            "main_report",
            "Use in final written report",
            "Clean main-report figure copied from report_ready.",
            "Use the companion captions and caveats.",
        )
    )
    for subdir, destination, category, use in [
        ("tables", MAIN_REPORT_DIR / "tables", "main_report", "Use in final written report"),
        ("latex_tables", MAIN_REPORT_DIR / "latex_tables", "main_report", "Use in LaTeX report"),
        ("captions", MAIN_REPORT_DIR / "captions", "main_report", "Use while writing figure/table captions"),
    ]:
        for source in sorted((report_ready / subdir).glob("*")):
            if source.is_file() and (source.name.startswith("table") or subdir == "captions"):
                row = _copy_file(source, destination / source.name, category, use, f"Report-ready {subdir.rstrip('s')} asset.", "Stable descriptive asset; no new modelling.")
                if row:
                    manifest_rows.append(row)
    for doc in MAIN_REPORT_DOCS:
        row = _copy_file(DOCS_DIR / doc, MAIN_REPORT_DIR / "reports" / doc, "main_report", "Use in final report writing", "Core report-writing document.", "Contains caveats; do not overclaim causal effects.")
        if row:
            manifest_rows.append(row)

    manifest_rows.extend(
        copy_pattern(
            report_ready / "figures",
            PRESENTATION_DIR / "figures",
            PRESENTATION_FIGURE_IDS,
            "presentation",
            "Use in presentation deck",
            "High-signal figure selected for presentation.",
            "Prefer simple story; avoid technical appendix detail unless asked.",
        )
    )
    for table in ["table02_final_archetypes.csv", "table04_model_results.csv", "table08_main_vs_appendix.csv"]:
        row = _copy_file(report_ready / "tables" / table, PRESENTATION_DIR / "tables" / table, "presentation", "Use for slide backup", "Compact presentation backup table.", "May be too dense for a main slide.")
        if row:
            manifest_rows.append(row)

    for source in sorted((report_ready / "figures").glob("*")):
        if any(source.name.startswith(prefix) for prefix in APPENDIX_FIGURE_PREFIXES):
            row = _copy_file(source, APPENDIX_DIR / "figures" / source.name, "appendix", "Use in appendix/future-work section", "Selected appendix figure copied from report_ready.", "Appendix result; not the main method.")
            if row:
                manifest_rows.append(row)
    for source in sorted((report_ready / "tables").glob("appendix_*")):
        row = _copy_file(source, APPENDIX_DIR / "tables" / source.name, "appendix", "Use in appendix/future-work section", "Selected appendix table copied from report_ready.", "Appendix result; not the main method.")
        if row:
            manifest_rows.append(row)
    for source in sorted((final_report / "appendix").rglob("*.md")):
        row = _copy_file(source, APPENDIX_DIR / "reports" / source.name, "appendix", "Use as appendix reference", "Packaged appendix report.", "Not a replacement for the stable Wyscout method.")
        if row:
            manifest_rows.append(row)
    for source in [
        DOCS_DIR / "ACTION_VALUE_APPENDIX_SUMMARY.md",
        DOCS_DIR / "ENHANCED_STATSBOMB_VALIDATION_APPENDIX.md",
        DOCS_DIR / "EXTERNAL_VALIDATION_DECISION.md",
    ]:
        row = _copy_file(source, APPENDIX_DIR / "reports" / source.name, "appendix", "Use as appendix reference", "Curated appendix decision document.", "Appendix/future-work context.")
        if row:
            manifest_rows.append(row)

    manifest = pd.DataFrame(
        manifest_rows,
        columns=[
            "asset_path",
            "asset_type",
            "source_path",
            "destination_path",
            "category",
            "recommended_use",
            "caption_or_description",
            "caveat",
        ],
    )
    manifest.to_csv(MANIFESTS_DIR / "deliverables_manifest.csv", index=False)
    return manifest


def archive_plan() -> pd.DataFrame:
    deliverables_manifest = MANIFESTS_DIR / "deliverables_manifest.csv"
    useful_assets_copied = deliverables_manifest.exists() and len(pd.read_csv(deliverables_manifest)) > 0
    rows = []
    for folder_name in EXPERIMENTAL_FOLDERS:
        path = OUTPUTS_DIR / folder_name
        exists = path.exists() and path.is_dir()
        protected = folder_name in PROTECTED_OUTPUT_FOLDERS or str(path).startswith(str(PROJECT_ROOT / "data"))
        eligible = bool(exists and useful_assets_copied and not protected)
        rows.append(
            {
                "folder_path": relative(path),
                "exists": exists,
                "eligible_for_archive": eligible,
                "archive_destination": f"outputs/archive/experimental_branches_<timestamp>/{folder_name}" if eligible else "",
                "mode_default": "dry-run",
                "reason": "Experimental branch; selected useful assets should be in deliverables before apply." if eligible else "Not eligible or missing.",
            }
        )
    return pd.DataFrame(rows)


def apply_archive(plan: pd.DataFrame, apply: bool = False) -> Path | None:
    destination_root = OUTPUTS_DIR / "archive" / f"experimental_branches_{timestamp()}"
    if not apply:
        return None
    destination_root.mkdir(parents=True, exist_ok=True)
    for _, row in plan.iterrows():
        if not bool(row["eligible_for_archive"]):
            continue
        source = PROJECT_ROOT / row["folder_path"]
        if not source.exists() or source.name in PROTECTED_OUTPUT_FOLDERS:
            continue
        shutil.move(str(source), str(destination_root / source.name))
    return destination_root


def audit_deliverables() -> pd.DataFrame:
    manifest_path = MANIFESTS_DIR / "deliverables_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    def count_category(category: str) -> int:
        return int(manifest["category"].eq(category).sum()) if not manifest.empty and "category" in manifest.columns else 0

    checks = [
        ("deliverables_folder_exists", DELIVERABLES_DIR.exists(), "Clean deliverables folder exists."),
        ("main_report_figures_exist", len(list((MAIN_REPORT_DIR / "figures").glob("fig*.png"))) >= 10, "Expected main-report PNG figures exist."),
        ("presentation_figures_exist", len(list((PRESENTATION_DIR / "figures").glob("*.png"))) >= 5, "Presentation figures exist."),
        ("appendix_assets_exist", count_category("appendix") > 0, "Appendix assets are listed in manifest."),
        ("manifest_exists", manifest_path.exists(), "Deliverables manifest exists."),
        ("archive_plan_exists", (PROJECT_AUDIT_DIR / "archive_plan.csv").exists(), "Dry-run archive plan exists."),
        ("project_navigation_exists", (DOCS_DIR / "PROJECT_NAVIGATION.md").exists(), "Project navigation doc exists."),
        ("readme_updated", (PROJECT_ROOT / "README.md").exists() and "outputs/deliverables/" in (PROJECT_ROOT / "README.md").read_text(encoding="utf-8"), "README points to deliverables."),
    ]
    return pd.DataFrame([{"check": name, "passed": bool(passed), "note": note} for name, passed, note in checks])
