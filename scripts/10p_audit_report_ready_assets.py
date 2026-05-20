import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.report_style import (  # noqa: E402
    REPORT_READY_CAPTIONS_DIR,
    REPORT_READY_FIGURES_DIR,
    REPORT_READY_MANIFEST_DIR,
    REPORT_READY_TABLES_DIR,
    prepare_report_ready_dirs,
)


MAIN_FIGURES = [f"fig{i:02d}" for i in range(1, 11)]
APPENDIX_FIGURES = ["appendix_figA1", "appendix_figA2", "appendix_figA3", "appendix_figA4"]
MAIN_TABLES = [f"table{i:02d}" for i in range(1, 9)]


def has_forbidden_columns(path: Path) -> bool:
    blocked = ("betting", "odds", "bookmaker", "wager")
    if path.suffix.lower() != ".csv":
        return False
    columns = pd.read_csv(path, nrows=0).columns
    return any(any(token in column.lower() for token in blocked) for column in columns)


def main() -> None:
    prepare_report_ready_dirs(archive_existing=False)
    manifest_path = REPORT_READY_MANIFEST_DIR / "report_ready_asset_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    fig_captions = pd.read_csv(REPORT_READY_CAPTIONS_DIR / "figure_captions.csv") if (REPORT_READY_CAPTIONS_DIR / "figure_captions.csv").exists() else pd.DataFrame()
    table_captions = pd.read_csv(REPORT_READY_CAPTIONS_DIR / "table_captions.csv") if (REPORT_READY_CAPTIONS_DIR / "table_captions.csv").exists() else pd.DataFrame()

    rows = []
    for prefix in MAIN_FIGURES:
        matches = list(REPORT_READY_FIGURES_DIR.glob(f"{prefix}_*.png"))
        stem = matches[0].stem if matches else prefix
        for suffix in [".png", ".pdf"]:
            path = REPORT_READY_FIGURES_DIR / f"{stem}{suffix}"
            relative_path = path.relative_to(PROJECT_ROOT).as_posix()
            rows.append(
                {
                    "asset_id": stem,
                    "asset_type": "figure",
                    "file": relative_path,
                    "exists": path.exists(),
                    "caption_exists": (not fig_captions.empty and stem in set(fig_captions["asset_id"])),
                    "in_manifest": (not manifest.empty and relative_path in set(manifest["file"])),
                    "forbidden_columns": False,
                    "outdated_name": stem.startswith("final_") or stem.startswith("team_success_"),
                }
            )
    for prefix in APPENDIX_FIGURES:
        matches = list(REPORT_READY_FIGURES_DIR.glob(f"{prefix}_*.png"))
        if not matches:
            continue
        stem = matches[0].stem
        for suffix in [".png", ".pdf"]:
            path = REPORT_READY_FIGURES_DIR / f"{stem}{suffix}"
            relative_path = path.relative_to(PROJECT_ROOT).as_posix()
            rows.append(
                {
                    "asset_id": stem,
                    "asset_type": "appendix_figure",
                    "file": relative_path,
                    "exists": path.exists(),
                    "caption_exists": (not fig_captions.empty and stem in set(fig_captions["asset_id"])),
                    "in_manifest": (not manifest.empty and relative_path in set(manifest["file"])),
                    "forbidden_columns": False,
                    "outdated_name": False,
                }
            )
    for prefix in MAIN_TABLES:
        matches = list(REPORT_READY_TABLES_DIR.glob(f"{prefix}_*.csv"))
        stem = matches[0].stem if matches else prefix
        for suffix in [".csv", ".md"]:
            path = REPORT_READY_TABLES_DIR / f"{stem}{suffix}"
            relative_path = path.relative_to(PROJECT_ROOT).as_posix()
            rows.append(
                {
                    "asset_id": stem,
                    "asset_type": "table",
                    "file": relative_path,
                    "exists": path.exists(),
                    "caption_exists": (not table_captions.empty and stem in set(table_captions["asset_id"])),
                    "in_manifest": (not manifest.empty and relative_path in set(manifest["file"])),
                    "forbidden_columns": has_forbidden_columns(path) if path.exists() else False,
                    "outdated_name": False,
                }
            )
    for path in sorted(REPORT_READY_TABLES_DIR.glob("appendix_*.csv")):
        stem = path.stem
        relative_path = path.relative_to(PROJECT_ROOT).as_posix()
        rows.append(
            {
                "asset_id": stem,
                "asset_type": "appendix_table",
                "file": relative_path,
                "exists": path.exists(),
                "caption_exists": (not table_captions.empty and stem in set(table_captions["asset_id"])),
                "in_manifest": (not manifest.empty and relative_path in set(manifest["file"])),
                "forbidden_columns": has_forbidden_columns(path),
                "outdated_name": False,
            }
        )

    robustness = pd.read_csv(PROJECT_ROOT / "outputs/final_report/tables/team_success_robustness_model_results.csv")
    rf = robustness[
        robustness["target"].eq("points_per_match")
        & robustness["validation"].eq("leave_one_competition_out")
        & robustness["model"].eq("random_forest")
    ].iloc[0]
    rows.append(
        {
            "asset_id": "stable_model_output_guard",
            "asset_type": "model_output_guard",
            "file": "outputs/final_report/tables/team_success_robustness_model_results.csv",
            "exists": True,
            "caption_exists": True,
            "in_manifest": True,
            "forbidden_columns": False,
            "outdated_name": False,
            "r2_matches_expected": abs(float(rf["r2"]) - 0.474359) < 0.001,
            "mae_matches_expected": abs(float(rf["mae"]) - 0.275682) < 0.001,
        }
    )
    audit = pd.DataFrame(rows)
    audit.to_csv(REPORT_READY_MANIFEST_DIR / "report_ready_audit.csv", index=False)
    missing = audit[(~audit["exists"]) | (~audit["caption_exists"]) | (~audit["in_manifest"]) | (audit["forbidden_columns"]) | (audit["outdated_name"])]
    print(f"Report-ready audit rows: {len(audit)}; warnings: {len(missing)}")
    if not missing.empty:
        print(missing.to_string(index=False))


if __name__ == "__main__":
    main()
