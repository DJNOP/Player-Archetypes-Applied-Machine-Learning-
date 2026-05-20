import shutil
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARCHIVE_OUTPUTS_DIR, DOCS_DIR, LATEST_OUTPUTS_DIR, OUTPUTS_DIR  # noqa: E402


FINAL_REPORT_DIR = OUTPUTS_DIR / "final_report"
FINAL_TABLES_DIR = FINAL_REPORT_DIR / "tables"
FINAL_FIGURES_DIR = FINAL_REPORT_DIR / "figures"
FINAL_REPORTS_DIR = FINAL_REPORT_DIR / "reports"
FINAL_APPENDIX_DIR = FINAL_REPORT_DIR / "appendix"
FINAL_APPENDIX_TABLES_DIR = FINAL_APPENDIX_DIR / "tables"
FINAL_APPENDIX_FIGURES_DIR = FINAL_APPENDIX_DIR / "figures"
FINAL_APPENDIX_REPORTS_DIR = FINAL_APPENDIX_DIR / "reports"
ACTION_VALUE_APPENDIX_DIR = FINAL_APPENDIX_DIR / "action_value"
ACTION_VALUE_APPENDIX_TABLES_DIR = ACTION_VALUE_APPENDIX_DIR / "tables"
ACTION_VALUE_APPENDIX_FIGURES_DIR = ACTION_VALUE_APPENDIX_DIR / "figures"
ACTION_VALUE_APPENDIX_REPORTS_DIR = ACTION_VALUE_APPENDIX_DIR / "reports"
ACTION_VALUE_APPENDIX_PLAYER_CARDS_DIR = ACTION_VALUE_APPENDIX_DIR / "player_cards"
ENHANCED_STATSBOMB_APPENDIX_DIR = FINAL_APPENDIX_DIR / "enhanced_statsbomb"
ENHANCED_STATSBOMB_TABLES_DIR = ENHANCED_STATSBOMB_APPENDIX_DIR / "tables"
ENHANCED_STATSBOMB_FIGURES_DIR = ENHANCED_STATSBOMB_APPENDIX_DIR / "figures"
ENHANCED_STATSBOMB_REPORTS_DIR = ENHANCED_STATSBOMB_APPENDIX_DIR / "reports"

FINAL_FIGURES = [
    ("final_wyscout_archetype_pca_scatter.png", True),
    ("final_wyscout_archetype_feature_heatmap.png", True),
    ("team_archetype_top_bottom_heatmap.png", True),
    ("team_success_feature_importance_stability.png", True),
    ("team_success_predicted_vs_actual.png", True),
    ("squad_template_comparison.png", True),
    ("formation_fit_score_comparison.png", True),
    ("goalkeeper_archetype_feature_heatmap.png", True),
]

FINAL_TABLES = [
    ("final_wyscout_archetype_summary.csv", True),
    ("final_manual_archetype_label_mapping.csv", True),
    ("team_success_robustness_model_results.csv", True),
    ("team_success_feature_importance_stability.csv", True),
    ("top_bottom_archetype_comparison.csv", True),
    ("squad_template_model_informed.csv", True),
    ("available_data_candidate_starting_xi_with_gk.csv", True),
    ("recent_candidate_starting_xi_with_gk.csv", False),
    ("formation_fit_scores_available_data.csv", True),
    ("goalkeeper_archetype_summary.csv", True),
]

FINAL_REPORTS = [
    ("FINAL_PROJECT_SUMMARY.md", True),
    ("FINAL_REPORT_OUTLINE.md", True),
    ("PRESENTATION_OUTLINE.md", True),
    ("CLAIMS_AND_LIMITATIONS.md", True),
    ("FINAL_METHOD_DECISION.md", True),
    ("FINAL_ARCHETYPE_FOUNDATION_DECISION.md", True),
    ("TEAM_SUCCESS_ROBUSTNESS_REPORT.md", True),
    ("SQUAD_CONSTRUCTION_REPORT.md", True),
    ("TACTICAL_FORMATION_FIT_REPORT.md", True),
    ("GOALKEEPER_AND_TACTICS_EXTENSION_REPORT.md", True),
]

DEEP_DIVE_APPENDIX_TABLES = [
    ("data_source_comparison.csv", True),
    ("feature_ablation_results.csv", True),
    ("clustering_method_comparison.csv", True),
    ("archetype_granularity_results.csv", True),
    ("cluster_stability_bootstrap_results.csv", True),
    ("team_success_archetype_granularity_sensitivity.csv", True),
]

DEEP_DIVE_APPENDIX_FIGURES = [
    ("archetype_granularity_tradeoff.png", False),
    ("cluster_stability_comparison.png", False),
    ("team_success_granularity_comparison.png", False),
]

DEEP_DIVE_APPENDIX_REPORTS = [
    ("METHOD_DEEP_DIVE_SUMMARY.md", True),
]

ACTION_VALUE_VALIDATION_TABLES = [
    ("xt_grid_validation_summary.csv", True),
    ("player_action_value_ranking_reliability.csv", True),
    ("top_players_by_reliable_action_value.csv", True),
    ("suspicious_high_per90_players.csv", True),
    ("action_value_team_success_robustness.csv", True),
    ("action_value_team_success_null_test.csv", True),
    ("action_value_archetype_validation.csv", True),
]

ACTION_VALUE_LEARNING_TABLES = [
    ("action_value_player_rankings.csv", True),
    ("action_value_by_archetype.csv", True),
    ("action_value_archetype_experiment_results.csv", True),
]

ACTION_VALUE_FINAL_TABLES = [
    ("final_method_comparison_table.csv", True),
]

ACTION_VALUE_FIGURES = [
    ("xt_grid_heatmap_12x8.png", True, "learning"),
    ("action_value_team_success_model_comparison.png", True, "validation"),
    ("action_value_team_success_null_test.png", True, "validation"),
    ("action_value_by_archetype.png", True, "learning"),
    ("action_value_distribution_by_event_type.png", False, "validation"),
]

ACTION_VALUE_REPORTS = [
    ("ACTION_VALUE_LEARNING_SUMMARY.md", True, "learning"),
    ("ACTION_VALUE_METHOD_DECISION.md", True, "validation"),
    ("PLAYER_ACTION_VALUE_RANKING_AUDIT.md", True, "validation"),
    ("ACTION_VALUE_TEAM_SUCCESS_ROBUSTNESS_REPORT.md", True, "validation"),
    ("ACTION_VALUE_APPENDIX_SUMMARY.md", True, "root"),
    ("ACTION_VALUE_REPORT_SNIPPET.md", True, "root"),
]

ENHANCED_STATSBOMB_TABLES = [
    ("enhanced_overlap_improvement_summary.csv", True, "Feature-overlap improvement summary"),
    ("enhanced_assignment_quality.csv", True, "Enhanced assignment quality"),
    ("statsbomb_assignment_confidence_comparison.csv", True, "Confidence before/after enhancement"),
    ("enhanced_named_player_validation.csv", True, "Named-player validation cases"),
    ("enhanced_statsbomb_wyscout_feature_mapping.csv", True, "Enhanced feature mapping"),
    ("statsbomb_360_availability.csv", True, "StatsBomb 360 availability"),
    ("statsbomb_360_context_feature_summary.csv", True, "Sparse 360 context feature summary"),
]

ENHANCED_STATSBOMB_FIGURES = [
    ("enhanced_statsbomb_named_player_projection.png", True),
    ("enhanced_statsbomb_named_player_projection.pdf", False),
    ("statsbomb_confidence_before_after_enhancement.png", True),
    ("statsbomb_confidence_before_after_enhancement.pdf", False),
    ("enhanced_wyscout_statsbomb_archetype_distribution.png", False),
    ("enhanced_wyscout_statsbomb_archetype_distribution.pdf", False),
    ("enhanced_feature_overlap_improvement.png", False),
    ("enhanced_feature_overlap_improvement.pdf", False),
]

ENHANCED_STATSBOMB_REPORTS = [
    ("STATSBOMB_OVERLAP_IMPROVEMENT_SUMMARY.md", True),
    ("ENHANCED_STATSBOMB_NAMED_PLAYER_VALIDATION.md", True),
    ("STATSBOMB_360_ACQUISITION_AUDIT.md", True),
]


def archive_dirs(project_root: Path = PROJECT_ROOT) -> list[Path]:
    archive_root = project_root / "outputs" / "archive"
    if not archive_root.exists():
        return []
    return sorted([path for path in archive_root.iterdir() if path.is_dir()], key=lambda path: path.name, reverse=True)


def find_latest_or_archive(kind: str, filename: str, project_root: Path = PROJECT_ROOT) -> Path | None:
    latest_candidate = project_root / "outputs" / "latest" / kind / filename
    if latest_candidate.exists():
        return latest_candidate
    for archive_dir in archive_dirs(project_root):
        candidate = archive_dir / kind / filename
        if candidate.exists():
            return candidate
    return None


def find_doc(filename: str, project_root: Path = PROJECT_ROOT) -> Path | None:
    candidates = [
        project_root / "docs" / filename,
        project_root / "outputs" / "latest" / "reports" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for archive_dir in archive_dirs(project_root):
        candidate = archive_dir / "reports" / filename
        if candidate.exists():
            return candidate
    return None


def find_deep_dive_asset(kind: str, filename: str, project_root: Path = PROJECT_ROOT) -> Path | None:
    candidates = [
        project_root / "outputs" / "deep_dive" / kind / filename,
        project_root / "docs" / "deep_dive" / filename if kind == "reports" else None,
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


def find_action_value_asset(kind: str, filename: str, source_group: str, project_root: Path = PROJECT_ROOT) -> Path | None:
    if kind == "reports":
        candidates = {
            "learning": [project_root / "docs" / "action_value_learning" / filename],
            "validation": [project_root / "docs" / "action_value_validation" / filename],
            "root": [project_root / "docs" / filename],
        }.get(source_group, [])
    else:
        base_kind = "figures" if kind == "figures" else "tables"
        candidates = {
            "learning": [project_root / "outputs" / "action_value_learning" / base_kind / filename],
            "validation": [project_root / "outputs" / "action_value_validation" / base_kind / filename],
            "final": [project_root / "outputs" / "final_report" / "appendix" / "action_value" / base_kind / filename],
        }.get(source_group, [])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def find_enhanced_statsbomb_asset(kind: str, filename: str, project_root: Path = PROJECT_ROOT) -> Path | None:
    if kind == "reports":
        candidates = [project_root / "docs" / "statsbomb_overlap_improvement" / filename]
    else:
        candidates = [project_root / "outputs" / "statsbomb_overlap_improvement" / kind / filename]
    aliases = {
        "wyscout_vs_enhanced_statsbomb_archetype_distribution.png": "enhanced_wyscout_statsbomb_archetype_distribution.png",
        "wyscout_vs_enhanced_statsbomb_archetype_distribution.pdf": "enhanced_wyscout_statsbomb_archetype_distribution.pdf",
        "enhanced_feature_overlap_bar_chart.png": "enhanced_feature_overlap_improvement.png",
        "enhanced_feature_overlap_bar_chart.pdf": "enhanced_feature_overlap_improvement.pdf",
    }
    if filename in aliases:
        candidates.append(project_root / "outputs" / "statsbomb_overlap_improvement" / kind / aliases[filename])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def build_external_validation_comparison(project_root: Path = PROJECT_ROOT) -> Path | None:
    ENHANCED_STATSBOMB_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.append(
        {
            "validation_stage": "original small StatsBomb prototype",
            "snapshots": 153,
            "overlap_features": 16,
            "high_confidence": 1,
            "medium_confidence": 22,
            "low_confidence": 130,
            "named_player_quality": "useful but sparse",
            "conclusion": "Prototype only; good proof of concept but too small/thin for strong validation.",
        }
    )

    expanded_path = project_root / "outputs" / "open_data_expansion" / "tables" / "statsbomb_before_after_comparison.csv"
    if expanded_path.exists():
        expanded = pd.read_csv(expanded_path)
        row = expanded[expanded["dataset"].eq("open_data_expansion")].iloc[0]
        rows.append(
            {
                "validation_stage": "Phase 13 expanded StatsBomb",
                "snapshots": int(row["assigned_rows"]),
                "overlap_features": int(row["overlap_feature_count"]),
                "high_confidence": int(row["confidence_high"]),
                "medium_confidence": int(row["confidence_medium"]),
                "low_confidence": int(row["confidence_low"]),
                "named_player_quality": "broader coverage, same overlap bottleneck",
                "conclusion": "More rows improved coverage, but confidence remained capped by 17 overlapping features.",
            }
        )

    enhanced_path = project_root / "outputs" / "statsbomb_overlap_improvement" / "tables" / "enhanced_assignment_quality.csv"
    if enhanced_path.exists():
        enhanced = pd.read_csv(enhanced_path).iloc[0]
        rows.append(
            {
                "validation_stage": "Phase 13.2 enhanced StatsBomb",
                "snapshots": int(enhanced["assigned_rows"]),
                "overlap_features": int(enhanced["overlap_feature_count"]),
                "high_confidence": int(enhanced["confidence_high"]),
                "medium_confidence": int(enhanced["confidence_medium"]),
                "low_confidence": int(enhanced["confidence_low"]),
                "named_player_quality": "stronger appendix validation",
                "conclusion": "Enhanced derived features made StatsBomb a much stronger external validation branch, but still validation-only.",
            }
        )
    if not rows:
        return None
    path = ENHANCED_STATSBOMB_TABLES_DIR / "external_validation_comparison.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def collect_assets(project_root: Path = PROJECT_ROOT) -> pd.DataFrame:
    for path in [
        FINAL_TABLES_DIR,
        FINAL_FIGURES_DIR,
        FINAL_REPORTS_DIR,
        FINAL_APPENDIX_TABLES_DIR,
        FINAL_APPENDIX_FIGURES_DIR,
        FINAL_APPENDIX_REPORTS_DIR,
        ACTION_VALUE_APPENDIX_TABLES_DIR,
        ACTION_VALUE_APPENDIX_FIGURES_DIR,
        ACTION_VALUE_APPENDIX_REPORTS_DIR,
        ACTION_VALUE_APPENDIX_PLAYER_CARDS_DIR,
        ENHANCED_STATSBOMB_TABLES_DIR,
        ENHANCED_STATSBOMB_FIGURES_DIR,
        ENHANCED_STATSBOMB_REPORTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    rows = []
    for filename, required in FINAL_TABLES:
        rows.append(copy_asset("table", filename, required, FINAL_TABLES_DIR, find_latest_or_archive("tables", filename, project_root), category="main"))
    for filename, required in FINAL_FIGURES:
        rows.append(copy_asset("figure", filename, required, FINAL_FIGURES_DIR, find_latest_or_archive("figures", filename, project_root), category="main"))
    for filename, required in FINAL_REPORTS:
        rows.append(copy_asset("report", filename, required, FINAL_REPORTS_DIR, find_doc(filename, project_root), category="main"))
    for filename, required in DEEP_DIVE_APPENDIX_TABLES:
        rows.append(
            copy_asset(
                "table",
                filename,
                required,
                FINAL_APPENDIX_TABLES_DIR,
                find_deep_dive_asset("tables", filename, project_root),
                category="deep_dive_appendix",
            )
        )
    for filename, required in DEEP_DIVE_APPENDIX_FIGURES:
        rows.append(
            copy_asset(
                "figure",
                filename,
                required,
                FINAL_APPENDIX_FIGURES_DIR,
                find_deep_dive_asset("figures", filename, project_root),
                category="deep_dive_appendix",
            )
        )
    for filename, required in DEEP_DIVE_APPENDIX_REPORTS:
        rows.append(
            copy_asset(
                "report",
                filename,
                required,
                FINAL_APPENDIX_REPORTS_DIR,
                find_deep_dive_asset("reports", filename, project_root),
                category="deep_dive_appendix",
            )
        )
    for filename, required in ACTION_VALUE_VALIDATION_TABLES:
        rows.append(
            copy_asset(
                "table",
                filename,
                required,
                ACTION_VALUE_APPENDIX_TABLES_DIR,
                find_action_value_asset("tables", filename, "validation", project_root),
                category="action_value_appendix",
            )
        )
    for filename, required in ACTION_VALUE_LEARNING_TABLES:
        rows.append(
            copy_asset(
                "table",
                filename,
                required,
                ACTION_VALUE_APPENDIX_TABLES_DIR,
                find_action_value_asset("tables", filename, "learning", project_root),
                category="action_value_appendix",
            )
        )
    for filename, required in ACTION_VALUE_FINAL_TABLES:
        rows.append(
            copy_asset(
                "table",
                filename,
                required,
                ACTION_VALUE_APPENDIX_TABLES_DIR,
                find_action_value_asset("tables", filename, "final", project_root),
                category="action_value_appendix",
            )
        )
    for filename, required, source_group in ACTION_VALUE_FIGURES:
        rows.append(
            copy_asset(
                "figure",
                filename,
                required,
                ACTION_VALUE_APPENDIX_FIGURES_DIR,
                find_action_value_asset("figures", filename, source_group, project_root),
                category="action_value_appendix",
            )
        )
    for filename, required, source_group in ACTION_VALUE_REPORTS:
        rows.append(
            copy_asset(
                "report",
                filename,
                required,
                ACTION_VALUE_APPENDIX_REPORTS_DIR,
                find_action_value_asset("reports", filename, source_group, project_root),
                category="action_value_appendix",
            )
        )
    card_source_dir = project_root / "docs" / "action_value_player_cards"
    if card_source_dir.exists():
        for card_path in sorted(card_source_dir.glob("*.md")):
            rows.append(
                copy_asset(
                    "player_card",
                    card_path.name,
                    True,
                    ACTION_VALUE_APPENDIX_PLAYER_CARDS_DIR,
                    card_path,
                    category="action_value_appendix",
                )
            )
    for filename, required, _description in ENHANCED_STATSBOMB_TABLES:
        rows.append(
            copy_asset(
                "table",
                filename,
                required,
                ENHANCED_STATSBOMB_TABLES_DIR,
                find_enhanced_statsbomb_asset("tables", filename, project_root),
                category="enhanced_statsbomb_appendix",
            )
        )
    comparison_path = build_external_validation_comparison(project_root)
    rows.append(
        copy_asset(
            "table",
            "external_validation_comparison.csv",
            True,
            ENHANCED_STATSBOMB_TABLES_DIR,
            comparison_path,
            category="enhanced_statsbomb_appendix",
        )
    )
    for filename, required in ENHANCED_STATSBOMB_FIGURES:
        rows.append(
            copy_asset(
                "figure",
                filename,
                required,
                ENHANCED_STATSBOMB_FIGURES_DIR,
                find_enhanced_statsbomb_asset("figures", filename, project_root),
                category="enhanced_statsbomb_appendix",
            )
        )
    for filename, required in ENHANCED_STATSBOMB_REPORTS:
        rows.append(
            copy_asset(
                "report",
                filename,
                required,
                ENHANCED_STATSBOMB_REPORTS_DIR,
                find_enhanced_statsbomb_asset("reports", filename, project_root),
                category="enhanced_statsbomb_appendix",
            )
        )

    manifest = pd.DataFrame(rows)
    missing_required = manifest[(manifest["required"]) & (manifest["status"] == "missing")]
    if not missing_required.empty:
        missing = "\n".join(f"- {row.asset_type}: {row.filename}" for row in missing_required.itertuples())
        raise FileNotFoundError(f"Missing required final report assets:\n{missing}")
    return manifest


def copy_asset(
    asset_type: str,
    filename: str,
    required: bool,
    destination_dir: Path,
    source: Path | None,
    category: str,
) -> dict[str, object]:
    if source is None:
        return {
            "category": category,
            "asset_type": asset_type,
            "filename": filename,
            "required": required,
            "status": "missing",
            "source_path": "",
            "destination_path": "",
        }
    destination = destination_dir / filename
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    return {
        "category": category,
        "asset_type": asset_type,
        "filename": filename,
        "required": required,
        "status": "copied",
        "source_path": str(source),
        "destination_path": str(destination),
    }


def update_report_ready_manifest(project_root: Path = PROJECT_ROOT) -> None:
    report_ready_figures = project_root / "outputs" / "report_ready" / "figures"
    report_ready_manifest = project_root / "outputs" / "report_ready" / "manifest" / "report_ready_asset_manifest.csv"
    source_dir = project_root / "outputs" / "statsbomb_overlap_improvement" / "figures"
    source_stem = "enhanced_statsbomb_named_player_projection"
    report_stem = "appendix_figA11_enhanced_statsbomb_validation"
    if not source_dir.exists() or not report_ready_figures.exists():
        return
    report_ready_figures.mkdir(parents=True, exist_ok=True)
    rows = []
    for suffix in ["png", "pdf"]:
        source = source_dir / f"{source_stem}.{suffix}"
        if not source.exists():
            continue
        destination = report_ready_figures / f"{report_stem}.{suffix}"
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        rows.append(
            {
                "asset_type": "figure",
                "asset_id": report_stem,
                "file": f"outputs/report_ready/figures/{report_stem}.{suffix}",
                "format": suffix,
                "caption_available": True,
                "section": "Appendix",
            }
        )
    if not rows:
        return
    existing = pd.read_csv(report_ready_manifest) if report_ready_manifest.exists() else pd.DataFrame()
    pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(
        ["asset_type", "asset_id", "file"], keep="last"
    ).to_csv(report_ready_manifest, index=False)


def main() -> None:
    manifest = collect_assets(PROJECT_ROOT)
    update_report_ready_manifest(PROJECT_ROOT)
    manifest_path = FINAL_REPORT_DIR / "final_report_asset_manifest.csv"
    if manifest_path.exists():
        existing_manifest = pd.read_csv(manifest_path)
        generated_categories = set(manifest["category"].dropna().astype(str))
        preserved = existing_manifest[
            ~existing_manifest["category"].astype(str).isin(generated_categories)
        ]
        if not preserved.empty:
            manifest = pd.concat([manifest, preserved], ignore_index=True).drop_duplicates(
                ["category", "asset_type", "filename", "destination_path"], keep="first"
            )
    manifest.to_csv(manifest_path, index=False)
    copied_tables = int(((manifest["asset_type"] == "table") & (manifest["status"] == "copied")).sum())
    copied_figures = int(((manifest["asset_type"] == "figure") & (manifest["status"] == "copied")).sum())
    copied_reports = int(((manifest["asset_type"] == "report") & (manifest["status"] == "copied")).sum())
    appendix_assets = int(((manifest["category"] == "deep_dive_appendix") & (manifest["status"] == "copied")).sum())
    action_value_assets = int(((manifest["category"] == "action_value_appendix") & (manifest["status"] == "copied")).sum())
    enhanced_statsbomb_assets = int(((manifest["category"] == "enhanced_statsbomb_appendix") & (manifest["status"] == "copied")).sum())
    print("Final report assets collected.")
    print(f"Manifest: {manifest_path}")
    print(f"Tables copied: {copied_tables}")
    print(f"Figures copied: {copied_figures}")
    print(f"Reports copied: {copied_reports}")
    print(f"Deep-dive appendix assets copied: {appendix_assets}")
    print(f"Action-value appendix assets copied: {action_value_assets}")
    print(f"Enhanced StatsBomb appendix assets copied: {enhanced_statsbomb_assets}")


if __name__ == "__main__":
    main()
