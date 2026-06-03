from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "outputs" / "final_wyscout_outfield"

REQUIRED_STEMS = [
    "fig01_data_pipeline",
    "fig_raw_event_data_example",
    "fig02_wyscout_data_overview",
    "fig03_competition_coverage",
    "fig04_role_group_distribution",
    "fig05_named_player_archetype_map",
    "fig06_archetype_centres_map",
    "fig07_archetype_feature_matrix",
    "fig07b_archetype_feature_matrix_simplified",
    "fig08_model_performance",
    "fig09_predicted_vs_actual_team_success",
    "fig10_top_bottom_archetype_differences",
    "fig11_team_composition_feature_importance",
    "fig12_squad_template_balance",
    "fig14_null_model_validation",
    "fig15_residual_diagnostics",
]

FORBIDDEN_FINAL_TERMS = [
    "goalkeeper",
    "statsbomb",
    "superliga",
    "sportmonks",
    "domain_shift",
    "domain-shift",
    "source_classifier",
    "action_value",
    "action-value",
    "xt_grid",
    "xT",
    "combined",
]


def test_final_outfield_folder_and_required_exports_exist():
    assert OUT.exists()
    for folder in ["png", "pdf", "svg", "presentation_clean", "tables", "manifests"]:
        assert (OUT / folder).exists()
    for stem in REQUIRED_STEMS:
        assert (OUT / "png" / f"{stem}.png").exists()
        assert (OUT / "pdf" / f"{stem}.pdf").exists()
        assert (OUT / "presentation_clean" / f"{stem}.png").exists()


def test_final_outfield_manifest_and_tables_exist():
    manifest = OUT / "manifests" / "final_wyscout_outfield_manifest.csv"
    assert manifest.exists()
    rows = pd.read_csv(manifest)
    filenames = set(rows["filename"])
    for stem in REQUIRED_STEMS:
        assert f"{stem}.png" in filenames
    for table in [
        "final_data_inventory_summary.csv",
        "final_archetype_summary.csv",
        "final_named_player_examples.csv",
        "final_model_performance_summary.csv",
        "final_model_validation_metrics.csv",
        "final_null_model_validation.csv",
        "final_feature_label_mapping.csv",
        "final_team_success_summary.csv",
        "final_top_quartile_classification_metrics.csv",
        "final_plot_selection.csv",
        "final_presentation_plot_selection.csv",
        "final_choices_and_challenges.csv",
        "raw_wyscout_data_summary.csv",
        "raw_wyscout_event_examples.csv",
        "archetype_centre_label_table.csv",
    ]:
        assert (OUT / "tables" / table).exists()


def test_no_non_main_assets_in_final_outfield_folder():
    paths = [path.relative_to(OUT).as_posix().lower() for path in OUT.rglob("*") if path.is_file()]
    offenders = [path for path in paths for term in FORBIDDEN_FINAL_TERMS if term.lower() in path]
    assert offenders == []


def test_final_polish_tables_are_specific_and_clean():
    examples = pd.read_csv(OUT / "tables" / "raw_wyscout_event_examples.csv")
    assert len(examples) >= 5
    assert examples["minute"].nunique() >= 4
    assert examples["event_type"].nunique() >= 4
    assert pd.to_numeric(examples["minute"], errors="coerce").max() > 0

    null_validation = pd.read_csv(OUT / "tables" / "final_null_model_validation.csv")
    assert len(null_validation) >= 200
    assert int(null_validation["n_permutations"].iloc[0]) >= 200

    labels = pd.read_csv(OUT / "tables" / "final_feature_label_mapping.csv")
    assert not labels["clean_label"].str.contains("share:|minutes:", case=False, regex=True).any()


def test_stable_wyscout_outputs_remain_unchanged():
    players = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv")
    assert len(players) == 1971
    assert players["final_manual_label"].nunique() == 18
    metrics = pd.read_csv(PROJECT_ROOT / "outputs" / "latest" / "manifests" / "stable_metrics_snapshot.csv")
    r2 = float(metrics.loc[metrics["metric"].eq("stable_rf_logo_r2"), "value"].iloc[0])
    assert abs(r2 - 0.474359) < 0.001
