from pathlib import Path
import subprocess

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_text(path: str) -> str:
    return (PROJECT_ROOT / path).read_text(encoding="utf-8").lower()


def git_ls_files(*paths: str) -> list[str]:
    completed = subprocess.run(["git", "ls-files", *paths], cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def test_readme_points_to_slim_github_outputs():
    text = read_text("README.md")
    assert "outputs/final_plots/" in text
    assert "player-team-season snapshots" in text
    assert ("outputs/" + "report_ready") not in text
    assert ("outputs/" + "final_report") not in text


def test_navigation_and_usage_docs_point_to_final_plots():
    navigation = read_text("docs/PROJECT_NAVIGATION.md")
    report = read_text("docs/WHAT_TO_USE_FOR_REPORT.md")
    presentation = read_text("docs/WHAT_TO_USE_FOR_PRESENTATION.md")
    assert "outputs/final_plots/" in navigation
    assert ("outputs/" + "final_report") not in navigation
    assert ("outputs/" + "report_ready") not in navigation
    assert "outputs/final_plots/png/" in report
    assert "outputs/final_plots/manifest.csv" in report
    assert "outputs/final_plots/presentation/" in presentation


def test_final_plot_package_and_metadata_exist():
    assert (PROJECT_ROOT / "outputs" / "final_plots" / "manifest.csv").exists()
    assert (PROJECT_ROOT / "outputs" / "latest" / "manifests" / "stable_metrics_snapshot.csv").exists()
    assert (PROJECT_ROOT / "outputs" / "deliverables" / "manifests" / "deliverables_manifest.csv").exists()
    assert len(list((PROJECT_ROOT / "outputs" / "final_plots" / "png").glob("*.png"))) >= 20
    archive = PROJECT_ROOT / "outputs" / "final_plots" / "archive"
    if archive.exists():
        ignored = subprocess.run(["git", "check-ignore", "outputs/final_plots/archive"], cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
        assert ignored.returncode == 0


def test_data_and_historical_paths_are_not_tracked():
    assert git_ls_files("data/raw") == []
    assert git_ls_files("data/external") == []
    assert git_ls_files("data/processed") == []
    assert git_ls_files("local_archive") == []


def test_no_betting_or_odds_files_are_tracked():
    tracked = git_ls_files()
    blocked = ("betting", "odds", "bookmaker", "wager")
    assert not [path for path in tracked if any(token in path.lower() for token in blocked)]


def test_stable_metrics_snapshot_and_frozen_rows_are_unchanged():
    metrics = pd.read_csv(PROJECT_ROOT / "outputs" / "latest" / "manifests" / "stable_metrics_snapshot.csv")
    r2 = metrics[metrics["metric"].eq("stable_rf_logo_r2")].iloc[0]
    assert abs(float(r2["value"]) - 0.474359) < 0.001
    players = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv")
    assert len(players) == 1971
    assert players["final_manual_label"].nunique() == 18
