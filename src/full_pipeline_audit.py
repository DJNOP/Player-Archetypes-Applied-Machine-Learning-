from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DOCS_DIR, OUTPUTS_DIR, PROJECT_ROOT


AUDIT_DIR = OUTPUTS_DIR / "full_pipeline_audit"
AUDIT_TABLES_DIR = AUDIT_DIR / "tables"
AUDIT_FIGURES_DIR = AUDIT_DIR / "figures"
AUDIT_REPORTS_DIR = AUDIT_DIR / "reports"
AUDIT_DOCS_DIR = DOCS_DIR / "full_pipeline_audit"

FORBIDDEN_TOKENS = ("betting", "odds", "bookmaker", "wager")
DOMESTIC_COMPETITIONS = ["England", "France", "Germany", "Italy", "Spain"]


def prepare_full_pipeline_audit_dirs() -> None:
    for path in [AUDIT_TABLES_DIR, AUDIT_FIGURES_DIR, AUDIT_REPORTS_DIR, AUDIT_DOCS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def write_audit_doc(name: str, text: str) -> None:
    prepare_full_pipeline_audit_dirs()
    text = text.rstrip() + "\n"
    (AUDIT_DOCS_DIR / name).write_text(text, encoding="utf-8")
    (AUDIT_REPORTS_DIR / name).write_text(text, encoding="utf-8")


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def forbidden_columns(columns: list[str] | pd.Index) -> list[str]:
    return [column for column in columns if any(token in str(column).lower() for token in FORBIDDEN_TOKENS)]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv_if_exists(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, **kwargs)


def phase_from_script(path: Path) -> tuple[str, str, str]:
    name = path.name
    prefix = name[:2]
    if name.startswith("00_"):
        return "data_audit_download", "stable_or_setup", "safe_if_cached"
    if name.startswith("01"):
        return "feature_building", "stable_main" if "wyscout" in name else "legacy_or_source_specific", "may_overwrite_processed"
    if name.startswith("02"):
        return "clustering_and_label_freezing", "stable_main" if name.startswith(("02c", "02d", "02e")) else "experiment_or_validation", "rerun_with_caution"
    if name.startswith("03"):
        return "team_composition_and_success", "stable_main", "may_overwrite_latest_outputs"
    if name.startswith("04"):
        return "squad_construction_and_current_matching", "stable_or_appendix", "may_overwrite_latest_outputs"
    if name.startswith("05"):
        return "goalkeepers_and_tactics", "stable_extension", "may_overwrite_latest_outputs"
    if name.startswith("06"):
        return "method_deep_dive", "experimental_appendix", "safe_outputs_separate"
    if name.startswith("07"):
        return "rich_feature_learning", "experimental_appendix", "safe_outputs_separate"
    if name.startswith("08"):
        return "action_value_learning", "advanced_appendix", "safe_outputs_separate"
    if name.startswith("09"):
        return "counterfactual_team_building", "future_work_appendix", "safe_outputs_separate"
    if name.startswith("99"):
        return "final_packaging_and_reproduction", "stable_packaging", "rerun_with_caution"
    return f"phase_{prefix}", "unknown", "unknown"


def expected_outputs_for_script(script_name: str) -> list[str]:
    mapping = {
        "02e_freeze_manual_archetype_labels.py": [
            "data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv",
            "outputs/latest/tables/final_wyscout_archetype_summary.csv",
        ],
        "03a_build_wyscout_team_success_table.py": ["data/processed/wyscout/team_success_wyscout.csv"],
        "03b_build_team_archetype_composition.py": ["data/processed/wyscout/team_archetype_composition_wyscout.csv"],
        "03e_validate_team_success_robustness.py": ["outputs/latest/tables/team_success_robustness_model_results.csv"],
        "04a_build_successful_squad_templates.py": ["outputs/latest/tables/squad_template_model_informed.csv"],
        "05b_cluster_goalkeeper_archetypes.py": ["data/processed/goalkeepers/goalkeeper_archetypes.csv"],
        "05c_build_tactical_formation_fit.py": ["outputs/latest/tables/formation_fit_scores_available_data.csv"],
        "99_audit_final_project_outputs.py": ["outputs/latest/tables/final_output_audit.csv"],
        "99_collect_final_report_assets.py": ["outputs/final_report/final_report_asset_manifest.csv"],
    }
    if script_name.startswith("06"):
        return ["outputs/deep_dive/"]
    if script_name.startswith("07"):
        return ["outputs/deep_feature_learning/"]
    if script_name.startswith("08"):
        return ["outputs/action_value_learning/"]
    if script_name.startswith("09"):
        return ["outputs/counterfactual_team_building/"]
    return mapping.get(script_name, [])


def outputs_exist(outputs: list[str]) -> bool:
    if not outputs:
        return False
    return all((PROJECT_ROOT / output).exists() for output in outputs)


def audit_dataframe_quality(
    dataset_name: str,
    df: pd.DataFrame,
    key_columns: list[str] | None = None,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    key_columns = key_columns or []
    row_count = len(df)
    col_count = len(df.columns)
    missing_cells = int(df.isna().sum().sum()) if col_count else 0
    missing_pct = float(missing_cells / max(1, row_count * col_count))
    duplicate_keys = 0
    if key_columns and all(column in df.columns for column in key_columns):
        duplicate_keys = int(df.duplicated(key_columns).sum())
    blocked = forbidden_columns(df.columns)
    numeric = df.select_dtypes(include=[np.number])
    negative_numeric_cells = int((numeric < 0).sum().sum()) if not numeric.empty else 0
    negative_minutes_rows = 0
    for column in [c for c in df.columns if "minute" in c.lower()]:
        values = pd.to_numeric(df[column], errors="coerce")
        negative_minutes_rows += int((values < 0).sum())

    impossible_percentage_cells = 0
    pct_pattern = re.compile(r"(pct|percent|percentage|rate|share|accuracy|percentile)", re.I)
    for column in [c for c in df.columns if pct_pattern.search(c)]:
        values = pd.to_numeric(df[column], errors="coerce")
        finite = values[np.isfinite(values)]
        if finite.empty:
            continue
        # Most project share/rate fields are normalised to 0-1. Allow 0-100 only for explicitly named percent columns.
        upper = 100 if "percent" in column.lower() and finite.max() > 1 else 1
        impossible_percentage_cells += int(((finite < -1e-9) | (finite > upper + 1e-9)).sum())

    summary = {
        "dataset": dataset_name,
        "rows": row_count,
        "columns": col_count,
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_key_rows": duplicate_keys,
        "negative_numeric_cells": negative_numeric_cells,
        "negative_minutes_rows": negative_minutes_rows,
        "impossible_percentage_cells": impossible_percentage_cells,
        "forbidden_column_count": len(blocked),
        "forbidden_columns": "; ".join(blocked),
    }
    missingness = (
        df.isna()
        .mean()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "column", 0: "missing_pct"})
    )
    missingness.insert(0, "dataset", dataset_name)

    outlier_rows: list[dict[str, object]] = []
    if duplicate_keys:
        outlier_rows.append({"dataset": dataset_name, "issue": "duplicate_keys", "column": ";".join(key_columns), "count": duplicate_keys})
    if blocked:
        outlier_rows.append({"dataset": dataset_name, "issue": "forbidden_columns", "column": ";".join(blocked), "count": len(blocked)})
    for column in numeric.columns:
        values = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        if column.endswith("_per90") or "_per90" in column:
            high = int((values > 50).sum())
            if high:
                outlier_rows.append({"dataset": dataset_name, "issue": "high_per90_values", "column": column, "count": high})
        if values.lt(0).any() and not any(token in column.lower() for token in ["difference", "delta", "negative", "loss"]):
            outlier_rows.append({"dataset": dataset_name, "issue": "negative_values", "column": column, "count": int(values.lt(0).sum())})
    outliers = pd.DataFrame(outlier_rows, columns=["dataset", "issue", "column", "count"])
    return summary, missingness, outliers


def final_report_file_hashes() -> pd.DataFrame:
    root = OUTPUTS_DIR / "final_report"
    rows = []
    if root.exists():
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rows.append({"path": relative(path), "sha256": file_sha256(path), "size_bytes": path.stat().st_size})
    return pd.DataFrame(rows)


def update_final_report_manifest(entries: list[dict[str, object]]) -> None:
    manifest_path = OUTPUTS_DIR / "final_report" / "final_report_asset_manifest.csv"
    columns = ["category", "asset_type", "filename", "required", "status", "source_path", "destination_path"]
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame(columns=columns)
    for column in columns:
        if column not in manifest.columns:
            manifest[column] = ""
    new_rows = pd.DataFrame(entries)
    for column in columns:
        if column not in new_rows.columns:
            new_rows[column] = ""
    if not new_rows.empty:
        keys = set(zip(new_rows["category"], new_rows["filename"], new_rows["destination_path"]))
        keep = [
            (row["category"], row["filename"], row["destination_path"]) not in keys
            for _, row in manifest.iterrows()
        ]
        manifest = manifest.loc[keep, columns]
        manifest = pd.concat([manifest, new_rows[columns]], ignore_index=True)
    manifest.to_csv(manifest_path, index=False)
