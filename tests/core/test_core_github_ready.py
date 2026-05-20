from pathlib import Path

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
