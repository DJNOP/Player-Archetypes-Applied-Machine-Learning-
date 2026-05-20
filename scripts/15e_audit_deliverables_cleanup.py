import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.deliverables_cleanup import DELIVERABLES_DOCS_DIR, PROJECT_AUDIT_DIR, audit_deliverables, prepare_deliverables_dirs  # noqa: E402
from src.value_data import markdown_table  # noqa: E402


def guardrail_checks() -> pd.DataFrame:
    rows = []
    final_players_path = PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv"
    if final_players_path.exists():
        final_players = pd.read_csv(final_players_path)
        rows.append({"check": "frozen_wyscout_rows_1971", "passed": len(final_players) == 1971, "note": f"rows={len(final_players)}"})
        rows.append({"check": "frozen_archetype_count_18", "passed": final_players["final_manual_label"].nunique() == 18, "note": f"labels={final_players['final_manual_label'].nunique()}"})
    robustness_path = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "team_success_robustness_model_results.csv"
    if robustness_path.exists():
        robustness = pd.read_csv(robustness_path)
        rf = robustness[
            robustness["target"].eq("points_per_match")
            & robustness["validation"].eq("leave_one_competition_out")
            & robustness["model"].eq("random_forest")
        ]
        value = float(rf["r2"].iloc[0]) if not rf.empty else float("nan")
        rows.append({"check": "stable_rf_logo_r2_unchanged", "passed": abs(value - 0.474359) < 0.001, "note": f"r2={value:.6f}"})
    blocked = ("betting", "odds", "bookmaker", "wager")
    bad_files = []
    for path in (PROJECT_ROOT / "outputs" / "deliverables").rglob("*.csv"):
        columns = pd.read_csv(path, nrows=0).columns
        if any(any(token in column.lower() for token in blocked) for column in columns):
            bad_files.append(path.as_posix())
    rows.append({"check": "no_betting_or_odds_columns", "passed": not bad_files, "note": "; ".join(bad_files)})
    return pd.DataFrame(rows)


def main() -> None:
    prepare_deliverables_dirs(archive_existing=False)
    audit = pd.concat([audit_deliverables(), guardrail_checks()], ignore_index=True)
    audit.to_csv(PROJECT_AUDIT_DIR / "deliverables_cleanup_audit.csv", index=False)
    report = "# Deliverables Cleanup Audit\n\n"
    report += markdown_table(audit, max_rows=80)
    if not audit["passed"].all():
        report += "\n\nSome cleanup checks did not pass; inspect the table before freezing deliverables.\n"
    else:
        report += "\n\nAll cleanup checks passed. Stable model outputs and frozen labels remain unchanged.\n"
    (DELIVERABLES_DOCS_DIR / "DELIVERABLES_CLEANUP_AUDIT.md").write_text(report, encoding="utf-8")
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
