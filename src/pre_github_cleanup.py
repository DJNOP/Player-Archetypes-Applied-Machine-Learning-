from __future__ import annotations

import argparse
import ast
import fnmatch
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import DOCS_DIR, OUTPUTS_DIR, PROJECT_ROOT


CLEANUP_OUTPUT_DIR = OUTPUTS_DIR / "pre_github_cleanup"
CLEANUP_AUDIT_DIR = CLEANUP_OUTPUT_DIR / "audit"
CLEANUP_DOCS_DIR = DOCS_DIR / "pre_github_cleanup"
LOCAL_ARCHIVE_DIR = PROJECT_ROOT / "local_archive"
LOCAL_ARCHIVE_OUTPUTS_DIR = LOCAL_ARCHIVE_DIR / "outputs"
LOCAL_ARCHIVE_DOCS_DIR = LOCAL_ARCHIVE_DIR / "docs"
LOCAL_ARCHIVE_SCRIPTS_DIR = LOCAL_ARCHIVE_DIR / "scripts"
LOCAL_ARCHIVE_TESTS_DIR = LOCAL_ARCHIVE_DIR / "tests"
LOCAL_ARCHIVE_SRC_DIR = LOCAL_ARCHIVE_DIR / "src"
LOCAL_ARCHIVE_MANIFESTS_DIR = LOCAL_ARCHIVE_DIR / "manifests"

CORE_DOCS = {
    "PROJECT_NAVIGATION.md",
    "WHAT_TO_USE_FOR_REPORT.md",
    "WHAT_TO_USE_FOR_PRESENTATION.md",
    "FINAL_PROJECT_SUMMARY.md",
    "FINAL_METHOD_DECISION.md",
    "CLAIMS_AND_LIMITATIONS.md",
    "MAIN_RESULTS_VS_APPENDIX.md",
    "DATA_USAGE_EXPLANATION.md",
    "PROJECT_METHOD_RESUME.md",
    "METHOD_WORDING_SNIPPETS.md",
    "DATA_SOURCES.md",
    "TEAM_COMPOSITION_MODELLING_REPORT.md",
    "TEAM_SUCCESS_ROBUSTNESS_REPORT.md",
    "FINAL_REPORT_OUTLINE.md",
    "PRESENTATION_OUTLINE.md",
}

EXPERIMENTAL_OUTPUT_PATTERNS = [
    "deep_dive",
    "deep_dive_interpretation",
    "deep_feature_learning*",
    "action_value*",
    "counterfactual*",
    "more_data_and_visuals",
    "statsbomb*",
    "data_expansion_and_role_validation",
    "open_data_expansion",
    "value*",
]

EXPERIMENTAL_DOC_PATTERNS = [
    "deep_dive*",
    "deep_feature*",
    "action_value*",
    "counterfactual*",
    "open_data_expansion",
    "value*",
    "statsbomb*",
    "more_data*",
    "data_expansion*",
]

EXPERIMENTAL_SCRIPT_PREFIXES = ("06", "07", "08", "09", "11", "12", "13", "14")
CORE_SCRIPT_PREFIXES = ("00", "01", "02", "03", "04", "05", "10", "15", "16", "99")

GITIGNORE_PATTERNS = [
    ".venv/",
    "local_archive/",
    "__pycache__/",
    ".pytest_cache/",
    "data/raw/",
    "data/external/",
    "data/processed/",
    "outputs/archive/",
    "outputs/pre_github_cleanup/",
    "docs/pre_github_cleanup/",
    "outputs/deep*",
    "outputs/action_value*",
    "outputs/counterfactual*",
    "outputs/open_data_expansion/",
    "outputs/statsbomb*",
    "outputs/value*",
    "scripts/06*.py",
    "scripts/07*.py",
    "scripts/08*.py",
    "scripts/09*.py",
    "scripts/11*.py",
    "scripts/12*.py",
    "scripts/13*.py",
    "scripts/14*.py",
    "docs/deep_dive*",
    "docs/deep_feature*",
    "docs/action_value*",
    "docs/counterfactual*",
    "docs/open_data_expansion/",
    "docs/value*",
    "docs/statsbomb*",
    "docs/more_data*",
    "docs/data_expansion*",
    "*.pkl",
    "*.joblib",
    "*.parquet",
    ".ipynb_checkpoints/",
]

PHYSICAL_OUTPUT_ARCHIVE_CANDIDATES = [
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
    "full_pipeline_audit",
    "figures",
    "tables",
    "archive",
    "pre_github_cleanup",
]

PHYSICAL_DOC_KEEP = {
    "PROJECT_NAVIGATION.md",
    "WHAT_TO_USE_FOR_REPORT.md",
    "WHAT_TO_USE_FOR_PRESENTATION.md",
    "FINAL_PROJECT_SUMMARY.md",
    "FINAL_METHOD_DECISION.md",
    "CLAIMS_AND_LIMITATIONS.md",
    "MAIN_RESULTS_VS_APPENDIX.md",
    "DATA_SOURCES.md",
    "TEAM_COMPOSITION_MODELLING_REPORT.md",
    "TEAM_SUCCESS_ROBUSTNESS_REPORT.md",
    "FINAL_REPORT_OUTLINE.md",
    "PRESENTATION_OUTLINE.md",
    "LOCAL_CLEANUP_REPORT.md",
    "HISTORICAL_TESTS.md",
    "SRC_MODULE_CLEANUP_REPORT.md",
    "FINAL_GIT_READINESS.md",
}

PHYSICAL_DOC_DIR_KEEP = {"deliverables"}

PHYSICAL_DOC_ARCHIVE_DIRS = [
    "deep_dive",
    "deep_dive_interpretation",
    "deep_feature_learning",
    "deep_feature_learning_v2",
    "deep_feature_learning_v3",
    "action_value_learning",
    "action_value_validation",
    "action_value_player_cards",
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
    "full_pipeline_audit",
    "report_ready",
    "pre_github_cleanup",
    "archetype_profiles",
    "archetype_profiles_final",
    "archetype_profiles_reviewed",
]

OPTIONAL_SRC_PATTERNS = [
    "action_value*",
    "counterfactual*",
    "data_expansion_role_validation",
    "deep_*",
    "more_data_visuals",
    "player_entity_matching",
    "player_evolution",
    "role_taxonomy_comparison",
    "statsbomb*",
    "value_*",
    "zone_features",
    "possession_features_v2",
    "passing_network_features",
    "rich_feature_selection",
]

OLD_GITHUB_PATH_PATTERNS = [
    "outputs/report_ready",
    "outputs/final_report",
    "outputs/deliverables/main_report",
    "outputs/deliverables/presentation",
    "outputs/deliverables/appendix",
    "outputs/deep_dive",
    "outputs/action_value",
    "outputs/counterfactual",
    "outputs/value",
    "docs/pre_github_cleanup",
]

DELIVERABLE_DOC_KEEP_AFTER_GITHUB = {
    "DATA_USAGE_EXPLANATION.md",
    "DATA_LINEAGE_TABLE.md",
    "METHOD_WORDING_SNIPPETS.md",
    "PRESENTATION_SPEAKING_NOTES.md",
    "PROJECT_METHOD_RESUME.md",
    "LATEST_OUTPUT_SELECTION.md",
    "CLEAN_PLOT_SELECTION.md",
    "OPTIONAL_VISUAL_ASSETS.md",
}


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_cleanup_dirs() -> None:
    for path in [CLEANUP_OUTPUT_DIR, CLEANUP_AUDIT_DIR, CLEANUP_DOCS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def ensure_local_archive_dirs() -> None:
    for path in [
        LOCAL_ARCHIVE_OUTPUTS_DIR,
        LOCAL_ARCHIVE_DOCS_DIR,
        LOCAL_ARCHIVE_SCRIPTS_DIR,
        LOCAL_ARCHIVE_TESTS_DIR,
        LOCAL_ARCHIVE_SRC_DIR,
        LOCAL_ARCHIVE_MANIFESTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def ensure_gitignore_entries(entries: list[str]) -> None:
    gitignore = PROJECT_ROOT / ".gitignore"
    text = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""
    lines = text.splitlines()
    changed = False
    for entry in entries:
        if entry not in lines:
            lines.append(entry)
            changed = True
    if changed:
        gitignore.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_stable_metrics_snapshot() -> pd.DataFrame:
    latest_manifests = OUTPUTS_DIR / "latest" / "manifests"
    latest_manifests.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    player_path = PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv"
    if player_path.exists():
        players = pd.read_csv(player_path)
        rows.extend(
            [
                {"metric": "wyscout_final_player_rows", "value": len(players), "source": rel(player_path), "expected": 1971},
                {
                    "metric": "frozen_outfield_archetypes",
                    "value": players["final_manual_label"].nunique() if "final_manual_label" in players else pd.NA,
                    "source": rel(player_path),
                    "expected": 18,
                },
            ]
        )
    robustness_path = OUTPUTS_DIR / "final_report" / "tables" / "team_success_robustness_model_results.csv"
    if robustness_path.exists():
        robustness = pd.read_csv(robustness_path)
        row = robustness[
            robustness.get("target", pd.Series(dtype=str)).eq("points_per_match")
            & robustness.get("validation", pd.Series(dtype=str)).eq("leave_one_competition_out")
            & robustness.get("model", pd.Series(dtype=str)).eq("random_forest")
        ]
        if not row.empty:
            rows.append(
                {
                    "metric": "stable_rf_logo_r2",
                    "value": float(row.iloc[0]["r2"]),
                    "source": rel(robustness_path),
                    "expected": 0.474359,
                }
            )
    snapshot = pd.DataFrame(rows, columns=["metric", "value", "source", "expected"])
    snapshot.to_csv(latest_manifests / "stable_metrics_snapshot.csv", index=False)
    return snapshot


def move_path(source: Path, destination_root: Path) -> dict[str, object]:
    destination_root.mkdir(parents=True, exist_ok=True)
    destination = destination_root / source.name
    suffix = 1
    while destination.exists():
        destination = destination_root / f"{source.name}__{suffix}"
        suffix += 1
    shutil.move(str(source), str(destination))
    stats = file_stats(destination)
    return {
        "source_path": rel(source),
        "archive_path": rel(destination),
        "file_count": stats["file_count"],
        "total_size_bytes": stats["total_size_bytes"],
        "moved": True,
    }


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def markdown_table(df: pd.DataFrame, max_rows: int = 50) -> str:
    if df.empty:
        return "_No rows._"
    view = df.head(max_rows).fillna("")
    columns = list(view.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(str(row[col]).replace("\n", " ") for col in columns) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_Showing {max_rows} of {len(df)} rows._")
    return "\n".join(lines)


def file_stats(path: Path) -> dict[str, object]:
    if path.is_file():
        return {"file_count": 1, "total_size_bytes": path.stat().st_size}
    files = [item for item in path.rglob("*") if item.is_file()]
    return {
        "file_count": len(files),
        "total_size_bytes": int(sum(item.stat().st_size for item in files)),
    }


def matches_any(name: str, patterns: list[str] | tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def classify_output_dir(path: Path) -> tuple[str, str, str]:
    name = path.name
    if name in {"final_plots", "deliverables"}:
        return "keep_deliverable", "keep", "Clean final plots or deliverables."
    if name == "latest":
        return "keep_deliverable", "keep_selected", "Keep README and manifests in Git; local figures remain useful."
    if name == "pre_github_cleanup":
        return "ignore_local", "keep_local_ignored", "Generated cleanup audit outputs."
    if name == "archive":
        return "ignore_local", "keep_local_ignored", "Historical archive, ignored for Git."
    if name in {"figures", "tables"}:
        return "delete_generated", "ignore_or_archive", "Legacy generated output duplicated by final plots."
    if name in {"final_report", "report_ready"}:
        return "archive_experimental", "archive_after_review", "Superseded by final_plots and deliverables, but retained locally for tests."
    if matches_any(name, EXPERIMENTAL_OUTPUT_PATTERNS):
        return "archive_experimental", "archive_after_review", "Experimental or appendix branch."
    if name == "full_pipeline_audit":
        return "keep_optional", "keep_summary", "Audit outputs support project provenance."
    return "unclear", "review", "No automatic cleanup decision."


def classify_doc(path: Path) -> tuple[str, str, str]:
    name = path.name
    if path.is_file() and name in CORE_DOCS:
        return "keep_core", "keep", "Core reader-facing project document."
    if name in {"deliverables", "pre_github_cleanup"}:
        return "keep_core", "keep", "Current navigation or cleanup docs."
    if matches_any(name, EXPERIMENTAL_DOC_PATTERNS):
        return "archive_experimental", "archive_after_review", "Phase-specific appendix or experiment documentation."
    if path.is_dir():
        return "keep_optional", "review", "Documentation folder not in core list."
    if path.suffix.lower() == ".md":
        return "keep_optional", "review", "Markdown doc may be useful as project background."
    return "unclear", "review", "No automatic cleanup decision."


def classify_script(path: Path) -> tuple[str, str, str]:
    name = path.name
    if name in {
        "16a_build_final_plot_package.py",
        "16b_pre_github_cleanup_inventory.py",
        "16c_clean_outputs_for_github.py",
        "16d_clean_docs_for_github.py",
        "16e_clean_scripts_for_github.py",
        "16f_review_code_comments.py",
        "16g_git_readiness_check.py",
    }:
        return "final_plot_or_cleanup", "keep", "Final plotting or cleanup script."
    if name.startswith(EXPERIMENTAL_SCRIPT_PREFIXES):
        return "experimental", "archive_after_review", "Development-phase experiment script."
    if name.startswith(CORE_SCRIPT_PREFIXES):
        return "core_pipeline", "keep", "Core, final-output, audit, or reproduction script."
    return "unclear", "review", "No automatic cleanup decision."


def build_inventory() -> pd.DataFrame:
    ensure_cleanup_dirs()
    rows: list[dict[str, object]] = []

    sections = [
        ("top_level", PROJECT_ROOT, lambda p: p.parent == PROJECT_ROOT),
        ("outputs", OUTPUTS_DIR, lambda p: p.parent == OUTPUTS_DIR),
        ("docs", DOCS_DIR, lambda p: p.parent == DOCS_DIR),
        ("scripts", PROJECT_ROOT / "scripts", lambda p: p.is_file()),
        ("src", PROJECT_ROOT / "src", lambda p: p.is_file()),
        ("tests", PROJECT_ROOT / "tests", lambda p: p.is_file()),
    ]
    for area, root, selector in sections:
        if not root.exists():
            continue
        children = sorted([item for item in root.iterdir() if selector(item)])
        for item in children:
            stats = file_stats(item)
            status, recommendation, reason = classify_inventory_item(area, item)
            rows.append(
                {
                    "area": area,
                    "path": rel(item),
                    "kind": "directory" if item.is_dir() else "file",
                    "file_count": stats["file_count"],
                    "total_size_bytes": stats["total_size_bytes"],
                    "likely_status": status,
                    "recommendation": recommendation,
                    "reason": reason,
                }
            )
    return pd.DataFrame(rows)


def classify_inventory_item(area: str, item: Path) -> tuple[str, str, str]:
    if area == "outputs" and item.is_dir():
        return classify_output_dir(item)
    if area == "docs":
        return classify_doc(item)
    if area == "scripts":
        return classify_script(item)
    if area == "src":
        if matches_any(item.name, ["deep_*", "action_value*", "counterfactual*", "statsbomb*", "value_*"]):
            return "keep_optional", "keep_for_tests", "Imported by maintained tests; leave in place unless tests are pruned."
        return "keep_core", "keep", "Source module."
    if area == "tests":
        if "phase" in item.name:
            return "keep_optional", "keep_until_test_scope_pruned", "Historical phase regression test."
        return "keep_core", "keep", "Core test."
    if area == "top_level":
        if item.name in {"README.md", "requirements.txt", "requirements-optional.txt", ".gitignore", ".gitattributes", "AGENTS.md"}:
            return "keep_core", "keep", "Repository metadata."
        if item.name in {"data", "notebooks"}:
            return "ignore_local", "ignore", "Large/local project material should not be committed wholesale."
        return "keep_core", "keep", "Project folder."
    return "unclear", "review", "No automatic cleanup decision."


def write_inventory() -> pd.DataFrame:
    inventory = build_inventory()
    inventory.to_csv(CLEANUP_AUDIT_DIR / "pre_github_file_inventory.csv", index=False)
    report = "# Pre-GitHub File Inventory\n\n"
    report += "This inventory classifies repository areas for a readable first GitHub commit. It does not move files.\n\n"
    report += markdown_table(inventory, max_rows=120)
    (CLEANUP_DOCS_DIR / "PRE_GITHUB_FILE_INVENTORY.md").write_text(report, encoding="utf-8")
    return inventory


def write_repo_policy() -> None:
    ensure_cleanup_dirs()
    text = """# GitHub Repository Policy

## Keep In Git

- `README.md`
- `requirements.txt`
- `requirements-optional.txt` if optional dependencies remain useful
- `.gitignore`
- `.gitattributes`
- `AGENTS.md` if it reflects the current project workflow
- `src/`
- `scripts/` for useful, reproducible, final-output, cleanup, and audit scripts
- `tests/` for maintained tests
- `docs/` final/core documents
- `outputs/final_plots/`
- `outputs/latest/README_LATEST.md`
- `outputs/latest/manifests/`
- selected final figures when file size is acceptable

## Do Not Keep In Git

- `data/raw/`
- `data/external/`
- `data/processed/`
- `outputs/archive/`
- old experimental output folders
- huge generated tables
- temporary cache files
- downloaded public datasets
- local notebook checkpoints
- `.venv/`

## Local Policy

The current working tree still contains historical phase outputs because the full regression suite validates them. For the first GitHub commit, prefer `.gitignore` plus a reviewed archive plan over physically moving those folders until the test scope is narrowed.
"""
    (CLEANUP_DOCS_DIR / "GITHUB_REPO_POLICY.md").write_text(text, encoding="utf-8")


def build_output_cleanup_plan() -> pd.DataFrame:
    ensure_cleanup_dirs()
    rows = []
    for path in sorted([item for item in OUTPUTS_DIR.iterdir() if item.is_dir()]):
        status, recommendation, reason = classify_output_dir(path)
        protected = path.name in {"final_plots", "deliverables", "latest", "pre_github_cleanup"} or path.name == "archive"
        rows.append(
            {
                "folder_path": rel(path),
                "likely_status": status,
                "recommendation": recommendation,
                "protected_from_default_move": protected,
                "default_action": "plan_only",
                "apply_action": "move_to_outputs_archive" if status in {"archive_experimental", "delete_generated"} and not protected else "keep",
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def write_output_cleanup_plan(apply: bool = False) -> pd.DataFrame:
    plan = build_output_cleanup_plan()
    archive_root = OUTPUTS_DIR / "archive" / f"pre_github_cleanup_{timestamp()}"
    moved = []
    if apply:
        for _, row in plan.iterrows():
            if row["apply_action"] != "move_to_outputs_archive":
                continue
            source = PROJECT_ROOT / row["folder_path"]
            if not source.exists() or source.resolve().is_relative_to((PROJECT_ROOT / "data").resolve()):
                continue
            destination = archive_root / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            moved.append(rel(destination))
    plan["applied"] = bool(apply)
    plan["actual_destination"] = "; ".join(moved) if moved else ""
    plan.to_csv(CLEANUP_AUDIT_DIR / "output_cleanup_plan.csv", index=False)

    report = "# Output Cleanup Report\n\n"
    if apply:
        report += f"Apply mode moved {len(moved)} folders to `{rel(archive_root)}`.\n\n"
    else:
        report += "Default safe mode: no output folders were moved. The plan is ready for review.\n\n"
        report += "Reason: current phase tests still reference historical output folders, so physical archiving is deferred.\n\n"
    report += markdown_table(plan, max_rows=120)
    (CLEANUP_DOCS_DIR / "OUTPUT_CLEANUP_REPORT.md").write_text(report, encoding="utf-8")
    return plan


def prepare_physical_cleanup() -> pd.DataFrame:
    ensure_local_archive_dirs()
    ensure_gitignore_entries(["local_archive/", "outputs/pre_github_cleanup/", "docs/pre_github_cleanup/"])
    snapshot = write_stable_metrics_snapshot()
    rows = []
    for path in [
        LOCAL_ARCHIVE_OUTPUTS_DIR,
        LOCAL_ARCHIVE_DOCS_DIR,
        LOCAL_ARCHIVE_SCRIPTS_DIR,
        LOCAL_ARCHIVE_TESTS_DIR,
        LOCAL_ARCHIVE_SRC_DIR,
        LOCAL_ARCHIVE_MANIFESTS_DIR,
    ]:
        rows.append({"path": rel(path), "exists": path.exists(), "purpose": "Physical cleanup archive"})
    rows.append(
        {
            "path": "outputs/latest/manifests/stable_metrics_snapshot.csv",
            "exists": not snapshot.empty,
            "purpose": "Visible stable metrics snapshot for core tests after output archiving",
        }
    )
    report = pd.DataFrame(rows)
    report.to_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "physical_cleanup_prepare.csv", index=False)
    return report


def useful_final_assets_available() -> bool:
    required = [
        OUTPUTS_DIR / "final_plots" / "manifest.csv",
        OUTPUTS_DIR / "latest" / "manifests" / "latest_curated_manifest.csv",
        OUTPUTS_DIR / "latest" / "manifests" / "stable_metrics_snapshot.csv",
        OUTPUTS_DIR / "deliverables" / "manifests" / "deliverables_manifest.csv",
    ]
    return all(path.exists() and path.stat().st_size > 0 for path in required)


def apply_output_physical_cleanup() -> pd.DataFrame:
    ensure_local_archive_dirs()
    write_stable_metrics_snapshot()
    archive_root = LOCAL_ARCHIVE_OUTPUTS_DIR / timestamp()
    candidates = list(PHYSICAL_OUTPUT_ARCHIVE_CANDIDATES)
    if useful_final_assets_available():
        candidates.extend(["final_report", "report_ready"])
    rows = []
    for name in candidates:
        source = OUTPUTS_DIR / name
        if not source.exists() or not source.is_dir():
            rows.append({"source_path": rel(source), "archive_path": "", "file_count": 0, "total_size_bytes": 0, "moved": False, "reason": "missing"})
            continue
        if name in {"final_plots", "latest", "deliverables"}:
            rows.append({"source_path": rel(source), "archive_path": "", "file_count": 0, "total_size_bytes": 0, "moved": False, "reason": "protected"})
            continue
        row = move_path(source, archive_root)
        row["reason"] = "archived generated or experimental output"
        rows.append(row)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "output_cleanup_applied.csv", index=False)
    write_local_cleanup_report()
    return manifest


def apply_docs_physical_cleanup() -> pd.DataFrame:
    ensure_local_archive_dirs()
    archive_root = LOCAL_ARCHIVE_DOCS_DIR / timestamp()
    rows = []
    for item in sorted(DOCS_DIR.iterdir()):
        if item.name == "archive":
            continue
        keep = (item.is_file() and item.name in PHYSICAL_DOC_KEEP) or (item.is_dir() and item.name in PHYSICAL_DOC_DIR_KEEP)
        should_archive = item.name in PHYSICAL_DOC_ARCHIVE_DIRS or (item.is_file() and item.name not in PHYSICAL_DOC_KEEP)
        if keep or not should_archive:
            rows.append({"source_path": rel(item), "archive_path": "", "file_count": file_stats(item)["file_count"], "total_size_bytes": file_stats(item)["total_size_bytes"], "moved": False, "reason": "kept visible"})
            continue
        row = move_path(item, archive_root)
        row["reason"] = "archived old or phase-specific docs"
        rows.append(row)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "docs_cleanup_applied.csv", index=False)
    write_local_cleanup_report()
    return manifest


def visible_script_imports() -> set[str]:
    modules: set[str] = set()
    for path in (PROJECT_ROOT / "scripts").glob("*.py"):
        if path.name.startswith(EXPERIMENTAL_SCRIPT_PREFIXES):
            continue
        modules.update(imported_src_modules(path))
    return modules


def imported_src_modules(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
            modules.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("src."):
                    modules.add(alias.name.split(".")[1])
    return modules


def apply_scripts_physical_cleanup() -> pd.DataFrame:
    ensure_local_archive_dirs()
    archive_root = LOCAL_ARCHIVE_SCRIPTS_DIR / timestamp()
    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8", errors="ignore") if (PROJECT_ROOT / "README.md").exists() else ""
    reproduce_text = (PROJECT_ROOT / "scripts" / "99_reproduce_final_outputs.py").read_text(encoding="utf-8", errors="ignore") if (PROJECT_ROOT / "scripts" / "99_reproduce_final_outputs.py").exists() else ""
    rows = []
    for path in sorted((PROJECT_ROOT / "scripts").glob("*.py")):
        referenced = path.name in readme_text or path.name in reproduce_text
        should_archive = path.name.startswith(EXPERIMENTAL_SCRIPT_PREFIXES) and not referenced
        if not should_archive:
            rows.append({"source_path": rel(path), "archive_path": "", "file_count": 1, "total_size_bytes": path.stat().st_size, "moved": False, "reason": "kept visible"})
            continue
        row = move_path(path, archive_root)
        row["reason"] = "archived experimental script not referenced by README or reproduction script"
        rows.append(row)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "scripts_cleanup_applied.csv", index=False)
    write_local_cleanup_report()
    return manifest


def split_tests_core_vs_historical() -> pd.DataFrame:
    tests_dir = PROJECT_ROOT / "tests"
    core_dir = tests_dir / "core"
    historical_dir = tests_dir / "historical"
    core_dir.mkdir(parents=True, exist_ok=True)
    historical_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(tests_dir.glob("test*.py")):
        destination = historical_dir / path.name
        shutil.move(str(path), str(destination))
        rows.append({"source_path": rel(path), "destination_path": rel(destination), "moved": True, "reason": "historical full-project regression test"})
    core_test = core_dir / "test_core_github_ready.py"
    core_test.write_text(CORE_TEST_CONTENT, encoding="utf-8")
    pytest_ini = PROJECT_ROOT / "pytest.ini"
    pytest_ini.write_text("[pytest]\ntestpaths = tests/core\npython_files = test_*.py\n", encoding="utf-8")
    docs_text = """# Historical Tests

The old phase-by-phase regression tests were moved to `tests/historical/`.

The default GitHub test suite is intentionally smaller:

```bash
python -m pytest -q
```

It runs `tests/core/` and checks the frozen Wyscout row count, frozen archetype count, stable RF LOGO R2, final plot package, Git ignore policy, and README wording.

Historical tests are preserved for local archaeology. They may require artifacts and scripts now stored under `local_archive/`.
"""
    (DOCS_DIR / "HISTORICAL_TESTS.md").write_text(docs_text, encoding="utf-8")
    rows.append({"source_path": "", "destination_path": rel(core_test), "moved": False, "reason": "created core GitHub-ready test suite"})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "tests_split_applied.csv", index=False)
    return manifest


CORE_TEST_CONTENT = '''from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_frozen_wyscout_outputs_remain_stable():
    players = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv")
    assert len(players) == 1971
    assert players["final_manual_label"].nunique() == 18
    if "label_status" in players:
        assert set(players["label_status"]) == {"manual_frozen"}


def test_stable_rf_logo_metric_snapshot_is_unchanged():
    metrics = pd.read_csv(PROJECT_ROOT / "outputs" / "latest" / "manifests" / "stable_metrics_snapshot.csv")
    row = metrics[metrics["metric"].eq("stable_rf_logo_r2")].iloc[0]
    assert abs(float(row["value"]) - 0.474359) < 0.001


def test_final_plot_and_manifest_packages_exist():
    assert (PROJECT_ROOT / "outputs" / "final_plots" / "manifest.csv").exists()
    assert len(list((PROJECT_ROOT / "outputs" / "final_plots" / "png").glob("*.png"))) >= 20
    assert (PROJECT_ROOT / "outputs" / "latest" / "README_LATEST.md").exists()
    assert (PROJECT_ROOT / "outputs" / "latest" / "manifests" / "latest_curated_manifest.csv").exists()
    assert (PROJECT_ROOT / "outputs" / "deliverables" / "manifests" / "deliverables_manifest.csv").exists()


def test_readme_and_gitignore_are_github_ready():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "event data" in readme
    assert "player-team-season snapshots" in readme
    assert "archetypes" in readme
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ["data/raw/", "data/external/", "data/processed/", "local_archive/"]:
        assert pattern in gitignore


def test_no_betting_or_odds_columns_in_visible_manifests():
    blocked = ("betting", "odds", "bookmaker", "wager")
    for path in [
        PROJECT_ROOT / "outputs" / "final_plots" / "manifest.csv",
        PROJECT_ROOT / "outputs" / "latest" / "manifests" / "latest_curated_manifest.csv",
        PROJECT_ROOT / "outputs" / "deliverables" / "manifests" / "deliverables_manifest.csv",
    ]:
        columns = pd.read_csv(path, nrows=0).columns
        assert not any(any(token in column.lower() for token in blocked) for column in columns), path
'''


def visible_src_imports() -> set[str]:
    modules: set[str] = set()
    for root in [PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests" / "core"]:
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            modules.update(imported_src_modules(path))
    return modules


def audit_and_cleanup_src_modules() -> pd.DataFrame:
    ensure_local_archive_dirs()
    archive_root = LOCAL_ARCHIVE_SRC_DIR / timestamp()
    imported = visible_src_imports()
    rows = []
    for path in sorted((PROJECT_ROOT / "src").glob("*.py")):
        if path.name == "__init__.py":
            rows.append({"module": path.stem, "path": rel(path), "classification": "core", "imported_by_visible_code": True, "moved": False, "archive_path": "", "reason": "package marker"})
            continue
        optional = matches_any(path.stem, OPTIONAL_SRC_PATTERNS)
        imported_visible = path.stem in imported
        if optional and not imported_visible:
            row = move_path(path, archive_root)
            rows.append({"module": path.stem, "path": row["source_path"], "classification": "optional_or_experimental", "imported_by_visible_code": False, "moved": True, "archive_path": row["archive_path"], "reason": "not imported by visible scripts/core tests"})
        else:
            rows.append({"module": path.stem, "path": rel(path), "classification": "core_or_visible_dependency", "imported_by_visible_code": imported_visible, "moved": False, "archive_path": "", "reason": "kept for visible workflow"})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "src_cleanup_applied.csv", index=False)
    text = "# Source Module Cleanup Report\n\n"
    moved = int(manifest["moved"].sum()) if not manifest.empty else 0
    text += f"Moved {moved} optional source modules to `local_archive/src/`. Core and visible-script dependencies remain in `src/`.\n\n"
    text += markdown_table(manifest, max_rows=120)
    (DOCS_DIR / "SRC_MODULE_CLEANUP_REPORT.md").write_text(text, encoding="utf-8")
    return manifest


def write_local_cleanup_report() -> None:
    ensure_local_archive_dirs()
    outputs = pd.read_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "output_cleanup_applied.csv") if (LOCAL_ARCHIVE_MANIFESTS_DIR / "output_cleanup_applied.csv").exists() else pd.DataFrame()
    docs = pd.read_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "docs_cleanup_applied.csv") if (LOCAL_ARCHIVE_MANIFESTS_DIR / "docs_cleanup_applied.csv").exists() else pd.DataFrame()
    scripts = pd.read_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "scripts_cleanup_applied.csv") if (LOCAL_ARCHIVE_MANIFESTS_DIR / "scripts_cleanup_applied.csv").exists() else pd.DataFrame()
    text = "# Local Cleanup Report\n\n"
    text += "Files and folders were moved into `local_archive/`; nothing was deleted permanently.\n\n"
    for label, df in [("Outputs", outputs), ("Docs", docs), ("Scripts", scripts)]:
        if df.empty:
            text += f"## {label}\n\n_No cleanup manifest written yet._\n\n"
        else:
            text += f"## {label}\n\nMoved rows: {int(df['moved'].sum())}.\n\n"
    (DOCS_DIR / "LOCAL_CLEANUP_REPORT.md").write_text(text, encoding="utf-8")


def final_git_readiness_after_cleanup() -> pd.DataFrame:
    ensure_local_archive_dirs()
    rows = []
    visible_dirs = ["src", "scripts", "tests", "docs", "outputs", "local_archive"]
    for name in visible_dirs:
        path = PROJECT_ROOT / name
        if path.exists():
            stats = file_stats(path)
            rows.append({"check": f"{name}_visible_size", "status": "info", "detail": f"{stats['file_count']} files, {stats['total_size_bytes']} bytes"})
    metrics_path = OUTPUTS_DIR / "latest" / "manifests" / "stable_metrics_snapshot.csv"
    metrics_ok = False
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        r2 = metrics[metrics["metric"].eq("stable_rf_logo_r2")]
        metrics_ok = not r2.empty and abs(float(r2.iloc[0]["value"]) - 0.474359) < 0.001
    checks = [
        ("local_archive_ignored", looks_ignored(LOCAL_ARCHIVE_DIR), "`local_archive/` should stay local."),
        ("data_raw_ignored", looks_ignored(PROJECT_ROOT / "data" / "raw"), "`data/raw/` ignored."),
        ("data_external_ignored", looks_ignored(PROJECT_ROOT / "data" / "external"), "`data/external/` ignored."),
        ("data_processed_ignored", looks_ignored(PROJECT_ROOT / "data" / "processed"), "`data/processed/` ignored."),
        ("final_plots_exists", (OUTPUTS_DIR / "final_plots" / "manifest.csv").exists(), "Final plot manifest exists."),
        ("core_tests_configured", (PROJECT_ROOT / "pytest.ini").exists() and (PROJECT_ROOT / "tests" / "core").exists(), "Default pytest points at core tests."),
        ("stable_metrics_unchanged", metrics_ok, "Stable metrics snapshot matches accepted values."),
    ]
    rows.extend({"check": name, "status": "pass" if ok else "fail", "detail": detail} for name, ok, detail in checks)
    largest_rows = []
    for path in PROJECT_ROOT.rglob("*"):
        if ".git" in path.parts or path.is_dir() or looks_ignored(path):
            continue
        largest_rows.append({"path": rel(path), "size_bytes": path.stat().st_size})
    largest = pd.DataFrame(largest_rows).sort_values("size_bytes", ascending=False).head(30) if largest_rows else pd.DataFrame()
    largest.to_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "largest_visible_not_ignored_files.csv", index=False)
    report = pd.DataFrame(rows)
    report.to_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "final_git_readiness.csv", index=False)
    text = "# Final Git Readiness\n\n"
    text += markdown_table(report, max_rows=80)
    text += "\n\n## Largest Visible Not-Ignored Files\n\n"
    text += markdown_table(largest, max_rows=30)
    (DOCS_DIR / "FINAL_GIT_READINESS.md").write_text(text, encoding="utf-8")
    return report


def audit_github_visible_structure() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    visible_roots = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "AGENTS.md",
        PROJECT_ROOT / ".gitignore",
        PROJECT_ROOT / ".gitattributes",
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "scripts",
        PROJECT_ROOT / "tests" / "core",
        DOCS_DIR,
        OUTPUTS_DIR / "final_plots",
        OUTPUTS_DIR / "latest" / "README_LATEST.md",
        OUTPUTS_DIR / "latest" / "manifests",
        OUTPUTS_DIR / "deliverables" / "manifests",
    ]
    for root in visible_roots:
        if not root.exists():
            rows.append({"path": rel(root), "kind": "missing", "file_count": 0, "old_reference_count": 0, "old_references": "", "status": "missing"})
            continue
        stats = file_stats(root)
        old_refs: list[str] = []
        if root.name in {".gitignore", ".gitattributes"}:
            files = []
        elif root.is_dir() and root.name in {"scripts", "src"}:
            files = [root / "README.md"] if (root / "README.md").exists() else []
        else:
            files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".py", ".csv", ".txt", ".ini"}]
        files = [file for file in files if file.name != "GITHUB_STRUCTURE_AUDIT.md" and file.name != "github_visible_structure_audit.csv"]
        for file in files:
            try:
                text = file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            found = [pattern for pattern in OLD_GITHUB_PATH_PATTERNS if pattern in text]
            if found:
                old_refs.append(f"{rel(file)}: {', '.join(sorted(set(found)))}")
        rows.append(
            {
                "path": rel(root),
                "kind": "directory" if root.is_dir() else "file",
                "file_count": stats["file_count"],
                "old_reference_count": len(old_refs),
                "old_references": " | ".join(old_refs[:20]),
                "status": "ok" if not old_refs else "review_references",
            }
        )
    audit = pd.DataFrame(rows)
    manifest_dir = OUTPUTS_DIR / "latest" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(manifest_dir / "github_visible_structure_audit.csv", index=False)
    text = "# GitHub Visible Structure Audit\n\n"
    text += "This audit checks the slim GitHub-facing tree and flags stale references to old output/test/doc paths.\n\n"
    text += markdown_table(audit, max_rows=80)
    (DOCS_DIR / "GITHUB_STRUCTURE_AUDIT.md").write_text(text, encoding="utf-8")
    return audit


def move_post_github_outdated_assets() -> pd.DataFrame:
    ensure_local_archive_dirs()
    archive_root = LOCAL_ARCHIVE_DIR / "docs_post_github_cleanup" / timestamp()
    rows = []
    deliverables_dir = DOCS_DIR / "deliverables"
    if deliverables_dir.exists():
        for item in sorted(deliverables_dir.iterdir()):
            if item.name in DELIVERABLE_DOC_KEEP_AFTER_GITHUB:
                rows.append({"source_path": rel(item), "archive_path": "", "moved": False, "reason": "kept as current deliverables guidance"})
                continue
            row = move_path(item, archive_root)
            row["reason"] = "outdated deliverables cleanup/navigation doc"
            rows.append(row)
    final_plot_archive = OUTPUTS_DIR / "final_plots" / "archive"
    if final_plot_archive.exists():
        archive_plot_root = LOCAL_ARCHIVE_DIR / "final_plots_archive" / timestamp()
        row = move_path(final_plot_archive, archive_plot_root)
        row["reason"] = "old final plot archive is local-only"
        rows.append(row)
    latest_dir = OUTPUTS_DIR / "latest"
    if latest_dir.exists():
        latest_archive_root = LOCAL_ARCHIVE_DIR / "latest_post_github_cleanup" / timestamp()
        for name in ["figures", "tables", "reports", "presentation", "archive_phase155"]:
            source = latest_dir / name
            if source.exists():
                row = move_path(source, latest_archive_root)
                row["reason"] = "outputs/latest is metadata-only for GitHub"
                rows.append(row)
    deliverables_dir = OUTPUTS_DIR / "deliverables"
    if deliverables_dir.exists():
        deliverables_archive_root = LOCAL_ARCHIVE_DIR / "deliverables_post_github_cleanup" / timestamp()
        for name in ["main_report", "presentation", "appendix", "project_audit"]:
            source = deliverables_dir / name
            if source.exists():
                row = move_path(source, deliverables_archive_root)
                row["reason"] = "outputs/deliverables is manifest-only for GitHub"
                rows.append(row)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(LOCAL_ARCHIVE_MANIFESTS_DIR / "post_github_cleanup_moved.csv", index=False)
    refresh_slim_manifests()
    return manifest


def refresh_slim_manifests() -> None:
    final_manifest = OUTPUTS_DIR / "final_plots" / "manifest.csv"
    latest_manifest = OUTPUTS_DIR / "latest" / "manifests" / "latest_curated_manifest.csv"
    deliverables_manifest = OUTPUTS_DIR / "deliverables" / "manifests" / "deliverables_manifest.csv"
    if final_manifest.exists():
        final = pd.read_csv(final_manifest)
        latest_rows = []
        for _, row in final.iterrows():
            latest_rows.append(
                {
                    "asset_path": row.get("png_path", ""),
                    "asset_type": "png",
                    "source_path": row.get("png_path", ""),
                    "destination_path": row.get("png_path", ""),
                    "category": row.get("intended_use", "figure"),
                    "recommended_use": "Use from outputs/final_plots as the current figure package.",
                    "caption_or_description": row.get("short_description", ""),
                    "caveat": row.get("caveat", ""),
                }
            )
        pd.DataFrame(latest_rows).to_csv(latest_manifest, index=False)
        deliverables_rows = [
            {
                "asset_path": "outputs/final_plots/manifest.csv",
                "asset_type": "csv",
                "source_path": "outputs/final_plots/manifest.csv",
                "destination_path": "outputs/final_plots/manifest.csv",
                "category": "final_plots_metadata",
                "recommended_use": "Primary figure manifest for GitHub-facing project.",
                "caption_or_description": "Describes the final report and presentation figures.",
                "caveat": "Figures are prebuilt; raw data and old phase outputs are not included in Git.",
            },
            {
                "asset_path": "outputs/latest/manifests/stable_metrics_snapshot.csv",
                "asset_type": "csv",
                "source_path": "outputs/latest/manifests/stable_metrics_snapshot.csv",
                "destination_path": "outputs/latest/manifests/stable_metrics_snapshot.csv",
                "category": "stable_metrics_metadata",
                "recommended_use": "Core regression metric source.",
                "caption_or_description": "Stores accepted Wyscout row count, archetype count, and RF LOGO R2.",
                "caveat": "Snapshot only; raw and processed data are local/ignored.",
            },
        ]
        pd.DataFrame(deliverables_rows).to_csv(deliverables_manifest, index=False)
    metrics_path = OUTPUTS_DIR / "latest" / "manifests" / "stable_metrics_snapshot.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        metrics["source"] = metrics["metric"].map(
            {
                "wyscout_final_player_rows": "data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv (local ignored data)",
                "frozen_outfield_archetypes": "data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv (local ignored data)",
                "stable_rf_logo_r2": "stable accepted metric snapshot from local full-report run",
            }
        ).fillna(metrics.get("source", ""))
        metrics.to_csv(metrics_path, index=False)


def post_github_status_report(test_result: str = "Run `python -m pytest -q` for current status.") -> str:
    moved_path = LOCAL_ARCHIVE_MANIFESTS_DIR / "post_github_cleanup_moved.csv"
    moved = pd.read_csv(moved_path) if moved_path.exists() else pd.DataFrame()
    audit_path = OUTPUTS_DIR / "latest" / "manifests" / "github_visible_structure_audit.csv"
    audit = pd.read_csv(audit_path) if audit_path.exists() else pd.DataFrame()
    text = "# Post-GitHub Cleanup Report\n\n"
    text += "The GitHub-facing repository now treats `outputs/final_plots/` as the main figure package. `outputs/latest/` and `outputs/deliverables/manifests/` are metadata-only support folders.\n\n"
    if not moved.empty:
        moved_count = int(moved["moved"].sum())
        if moved_count:
            text += f"Moved {moved_count} outdated local entries into `local_archive/` on the latest run.\n\n"
        else:
            text += "No new entries were moved on the latest run; existing local archive contents are summarized below.\n\n"
    archive_counts = []
    for label, path in [
        ("outdated deliverables docs", LOCAL_ARCHIVE_DIR / "docs_post_github_cleanup"),
        ("old final plot archives", LOCAL_ARCHIVE_DIR / "final_plots_archive"),
        ("old latest subfolders", LOCAL_ARCHIVE_DIR / "latest_post_github_cleanup"),
        ("old deliverables subfolders", LOCAL_ARCHIVE_DIR / "deliverables_post_github_cleanup"),
    ]:
        count = len([file for file in path.rglob("*") if file.is_file()]) if path.exists() else 0
        archive_counts.append({"archive_area": label, "file_count": count})
    archive_df = pd.DataFrame(archive_counts)
    text += "## Local Archive Summary\n\n"
    text += markdown_table(archive_df, max_rows=20)
    text += "\n\n"
    if not audit.empty:
        stale = int(audit["old_reference_count"].sum())
        text += f"Visible-structure audit rows: {len(audit)}. Stale reference hits: {stale}.\n\n"
    text += f"Test status: {test_result}\n\n"
    text += "## Recommended Git Commands\n\n"
    text += "```bash\n"
    text += "git add README.md AGENTS.md .gitignore .gitattributes pytest.ini\n"
    text += "git add src scripts tests/core docs outputs/final_plots outputs/latest/README_LATEST.md outputs/latest/manifests outputs/deliverables/manifests\n"
    text += "git status --short --ignored\n"
    text += "git commit -m \"Polish GitHub documentation and slim output structure\"\n"
    text += "git push\n"
    text += "```\n"
    (DOCS_DIR / "POST_GITHUB_CLEANUP_REPORT.md").write_text(text, encoding="utf-8")
    return text


def build_docs_cleanup_plan() -> pd.DataFrame:
    ensure_cleanup_dirs()
    rows = []
    for path in sorted(DOCS_DIR.iterdir()):
        if path.name == "archive":
            continue
        status, recommendation, reason = classify_doc(path)
        rows.append(
            {
                "doc_path": rel(path),
                "likely_status": status,
                "recommendation": recommendation,
                "default_action": "plan_only",
                "apply_action": "move_to_docs_archive" if status == "archive_experimental" else "keep",
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def write_docs_cleanup_plan(apply: bool = False) -> pd.DataFrame:
    plan = build_docs_cleanup_plan()
    archive_root = DOCS_DIR / "archive" / f"pre_github_cleanup_{timestamp()}"
    moved = []
    if apply:
        for _, row in plan.iterrows():
            if row["apply_action"] != "move_to_docs_archive":
                continue
            source = PROJECT_ROOT / row["doc_path"]
            if not source.exists():
                continue
            destination = archive_root / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            moved.append(rel(destination))
    plan["applied"] = bool(apply)
    plan["actual_destination"] = "; ".join(moved) if moved else ""
    plan.to_csv(CLEANUP_AUDIT_DIR / "docs_cleanup_plan.csv", index=False)
    report = "# Docs Cleanup Report\n\n"
    if apply:
        report += f"Apply mode moved {len(moved)} doc entries to `{rel(archive_root)}`.\n\n"
    else:
        report += "Default safe mode: no docs were moved. Phase-specific docs are listed for review.\n\n"
    report += markdown_table(plan, max_rows=120)
    (CLEANUP_DOCS_DIR / "DOCS_CLEANUP_REPORT.md").write_text(report, encoding="utf-8")
    return plan


def build_script_cleanup_plan() -> pd.DataFrame:
    ensure_cleanup_dirs()
    rows = []
    scripts_dir = PROJECT_ROOT / "scripts"
    for path in sorted(scripts_dir.glob("*.py")):
        status, recommendation, reason = classify_script(path)
        rows.append(
            {
                "script_path": rel(path),
                "likely_status": status,
                "recommendation": recommendation,
                "default_action": "plan_only",
                "apply_action": "move_to_scripts_archive_experimental" if status == "experimental" else "keep",
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def write_script_cleanup_plan(apply: bool = False) -> pd.DataFrame:
    plan = build_script_cleanup_plan()
    archive_root = PROJECT_ROOT / "scripts" / "archive_experimental"
    moved = []
    if apply:
        archive_root.mkdir(parents=True, exist_ok=True)
        for _, row in plan.iterrows():
            if row["apply_action"] != "move_to_scripts_archive_experimental":
                continue
            source = PROJECT_ROOT / row["script_path"]
            if not source.exists():
                continue
            destination = archive_root / source.name
            shutil.move(str(source), str(destination))
            moved.append(rel(destination))
    plan["applied"] = bool(apply)
    plan["actual_destination"] = "; ".join(moved) if moved else ""
    plan.to_csv(CLEANUP_AUDIT_DIR / "script_cleanup_plan.csv", index=False)
    report = "# Scripts Cleanup Report\n\n"
    if apply:
        report += f"Apply mode moved {len(moved)} scripts into `scripts/archive_experimental/`.\n\n"
    else:
        report += "Default safe mode: no scripts were moved. Experimental scripts are identified for a later archive pass.\n\n"
    report += markdown_table(plan, max_rows=160)
    (CLEANUP_DOCS_DIR / "SCRIPTS_CLEANUP_REPORT.md").write_text(report, encoding="utf-8")
    return plan


def review_code_comments() -> pd.DataFrame:
    ensure_cleanup_dirs()
    rows = []
    for root in [PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"]:
        for path in sorted(root.glob("*.py")):
            text = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            comment_lines = [line for line in text if line.strip().startswith("#") and not line.strip().startswith("##")]
            long_comments = [line for line in comment_lines if len(line.strip()) > 120]
            phase_comments = [line for line in comment_lines if "Phase " in line or "phase " in line]
            rows.append(
                {
                    "path": rel(path),
                    "comment_line_count": len(comment_lines),
                    "long_comment_count": len(long_comments),
                    "phase_history_comment_count": len(phase_comments),
                    "recommendation": "review" if long_comments or phase_comments else "ok",
                }
            )
    report = pd.DataFrame(rows)
    report.to_csv(CLEANUP_AUDIT_DIR / "code_comment_review.csv", index=False)
    text = "# Code Comment Cleanup Report\n\n"
    text += "No code logic was changed. The scan flags long or phase-history comments for future manual cleanup.\n\n"
    text += markdown_table(report.sort_values(["recommendation", "long_comment_count"], ascending=[False, False]), max_rows=80)
    (CLEANUP_DOCS_DIR / "CODE_COMMENT_CLEANUP_REPORT.md").write_text(text, encoding="utf-8")
    return report


def looks_ignored(path: Path) -> bool:
    relative = rel(path)
    for pattern in GITIGNORE_PATTERNS:
        normalized = pattern.rstrip("/")
        if pattern.endswith("/") and (relative == normalized or relative.startswith(normalized + "/")):
            return True
        if fnmatch.fnmatch(relative, pattern):
            return True
        if fnmatch.fnmatch(path.name, pattern):
            return True
    if relative.startswith("outputs/latest/") and not (
        relative == "outputs/latest/README_LATEST.md" or relative.startswith("outputs/latest/manifests/")
    ):
        return True
    return False


def git_readiness_check() -> pd.DataFrame:
    ensure_cleanup_dirs()
    rows = [
        {
            "check": "data_raw_ignored",
            "status": "pass" if looks_ignored(PROJECT_ROOT / "data" / "raw") else "fail",
            "detail": "`data/raw/` should stay out of Git.",
        },
        {
            "check": "data_external_ignored",
            "status": "pass" if looks_ignored(PROJECT_ROOT / "data" / "external") else "fail",
            "detail": "`data/external/` should stay out of Git.",
        },
        {
            "check": "data_processed_ignored",
            "status": "pass" if looks_ignored(PROJECT_ROOT / "data" / "processed") else "fail",
            "detail": "`data/processed/` should stay out of Git.",
        },
        {
            "check": "final_plots_present",
            "status": "pass" if (OUTPUTS_DIR / "final_plots" / "manifest.csv").exists() else "fail",
            "detail": "Final plot package manifest is present.",
        },
        {
            "check": "readme_present",
            "status": "pass" if (PROJECT_ROOT / "README.md").exists() else "fail",
            "detail": "GitHub README exists.",
        },
        {
            "check": "tests_last_status",
            "status": "not_run_by_readiness_script",
            "detail": "Run `python -m pytest -q -p no:cacheprovider` for authoritative status.",
        },
    ]

    largest_rows = []
    ignored_count = 0
    candidate_count = 0
    for path in PROJECT_ROOT.rglob("*"):
        if ".git" in path.parts or path.is_dir():
            continue
        if looks_ignored(path):
            ignored_count += 1
            continue
        candidate_count += 1
        largest_rows.append({"path": rel(path), "size_bytes": path.stat().st_size})
    largest = pd.DataFrame(largest_rows).sort_values("size_bytes", ascending=False).head(25) if largest_rows else pd.DataFrame()
    largest.to_csv(CLEANUP_AUDIT_DIR / "largest_not_ignored_files.csv", index=False)
    rows.extend(
        [
            {"check": "candidate_file_count", "status": "info", "detail": str(candidate_count)},
            {"check": "ignored_file_count_estimate", "status": "info", "detail": str(ignored_count)},
        ]
    )
    report = pd.DataFrame(rows)
    report.to_csv(CLEANUP_AUDIT_DIR / "git_readiness_report.csv", index=False)
    text = "# Git Readiness Report\n\n"
    text += markdown_table(report, max_rows=80)
    text += "\n\n## Largest Not-Ignored Files\n\n"
    text += markdown_table(largest, max_rows=25)
    (CLEANUP_DOCS_DIR / "GIT_READINESS_REPORT.md").write_text(text, encoding="utf-8")
    return report


def parse_apply_arg(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--apply", action="store_true", help="Move/archive files. Default is plan-only.")
    return parser.parse_args()


def run_command(command: list[str]) -> tuple[int, str]:
    completed = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
    return completed.returncode, (completed.stdout + completed.stderr).strip()
