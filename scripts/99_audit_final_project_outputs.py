import shutil
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARCHIVE_OUTPUTS_DIR, LATEST_TABLES_DIR, OUTPUTS_DIR  # noqa: E402


CRITICAL_OUTPUTS = [
    "data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv",
    "data/processed/wyscout/team_success_wyscout.csv",
    "data/processed/wyscout/team_archetype_composition_wyscout.csv",
    "data/processed/goalkeepers/goalkeeper_archetypes.csv",
    "outputs/latest/tables/final_wyscout_archetype_summary.csv",
    "outputs/latest/tables/team_success_robustness_model_results.csv",
    "outputs/latest/tables/team_success_feature_importance_stability.csv",
    "outputs/latest/tables/squad_template_model_informed.csv",
    "outputs/latest/tables/formation_fit_scores_available_data.csv",
    "outputs/latest/tables/formation_fit_scores_recent_players.csv",
    "docs/FINAL_ARCHETYPE_FOUNDATION_DECISION.md",
    "docs/TEAM_SUCCESS_ROBUSTNESS_REPORT.md",
    "docs/SQUAD_CONSTRUCTION_REPORT.md",
    "docs/TACTICAL_FORMATION_FIT_REPORT.md",
    "docs/GOALKEEPER_AND_TACTICS_EXTENSION_REPORT.md",
]

OPTIONAL_OUTPUTS = [
    "outputs/latest/tables/recent_candidate_starting_xi_with_gk.csv",
    "outputs/latest/tables/recent_candidate_core_15_with_gk.csv",
    "outputs/latest/tables/recent_candidate_squad_23_with_gk.csv",
    "docs/FBREF_CURRENT_PLAYER_INPUT_REPORT.md",
    "docs/CURRENT_PLAYER_MATCHING_REPORT.md",
]


def archive_dirs(project_root: Path = PROJECT_ROOT) -> list[Path]:
    archive_root = project_root / "outputs" / "archive"
    if not archive_root.exists():
        return []
    return sorted([path for path in archive_root.iterdir() if path.is_dir()], key=lambda path: path.name, reverse=True)


def find_archived_equivalent(relative_path: str, project_root: Path = PROJECT_ROOT) -> Path | None:
    expected = Path(relative_path)
    latest_prefix = Path("outputs") / "latest"
    try:
        suffix = expected.relative_to(latest_prefix)
    except ValueError:
        return None
    for archive_dir in archive_dirs(project_root):
        candidate = archive_dir / suffix
        if candidate.exists():
            return candidate
    return None


def audit_outputs(
    project_root: Path = PROJECT_ROOT,
    restore_from_archive: bool = True,
) -> pd.DataFrame:
    rows = []
    for relative_path in CRITICAL_OUTPUTS:
        rows.append(check_one_output(relative_path, critical=True, project_root=project_root, restore_from_archive=restore_from_archive))
    for relative_path in OPTIONAL_OUTPUTS:
        rows.append(check_one_output(relative_path, critical=False, project_root=project_root, restore_from_archive=restore_from_archive))
    return pd.DataFrame(rows)


def check_one_output(relative_path: str, critical: bool, project_root: Path, restore_from_archive: bool) -> dict[str, object]:
    expected = project_root / relative_path
    if expected.exists():
        return {
            "relative_path": relative_path,
            "critical": critical,
            "status": "present",
            "found_path": str(expected),
            "restored_from_archive": False,
            "message": "",
        }

    archived = find_archived_equivalent(relative_path, project_root)
    if archived is not None and restore_from_archive:
        expected.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archived, expected)
        return {
            "relative_path": relative_path,
            "critical": critical,
            "status": "restored_from_archive",
            "found_path": str(archived),
            "restored_from_archive": True,
            "message": "Expected latest output was restored from the most recent archive.",
        }
    if archived is not None:
        return {
            "relative_path": relative_path,
            "critical": critical,
            "status": "available_in_archive",
            "found_path": str(archived),
            "restored_from_archive": False,
            "message": "Expected latest output is absent but an archived copy exists.",
        }
    return {
        "relative_path": relative_path,
        "critical": critical,
        "status": "missing",
        "found_path": "",
        "restored_from_archive": False,
        "message": "Critical output is missing." if critical else "Optional output is missing.",
    }


def validate_audit(audit: pd.DataFrame) -> None:
    missing_critical = audit[(audit["critical"]) & (audit["status"] == "missing")]
    if not missing_critical.empty:
        missing = "\n".join(f"- {path}" for path in missing_critical["relative_path"])
        raise FileNotFoundError(f"Missing critical final project outputs:\n{missing}")


def main() -> None:
    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    audit = audit_outputs(PROJECT_ROOT, restore_from_archive=True)
    audit_path = LATEST_TABLES_DIR / "final_output_audit.csv"
    audit.to_csv(audit_path, index=False)
    validate_audit(audit)
    critical_missing = int(((audit["critical"]) & (audit["status"] == "missing")).sum())
    optional_missing = int((~audit["critical"] & (audit["status"] == "missing")).sum())
    restored = int(audit["restored_from_archive"].sum())
    print("Final output audit passed.")
    print(f"Audit table: {audit_path}")
    print(f"Critical missing: {critical_missing}")
    print(f"Optional missing: {optional_missing}")
    print(f"Restored from archive: {restored}")


if __name__ == "__main__":
    main()
