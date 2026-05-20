import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ReproStep:
    name: str
    command: list[str]
    output: str | None = None
    run_if_output_missing: bool = False
    optional: bool = False
    requires_existing_input: str | None = None


REPRODUCTION_STEPS = [
    ReproStep(
        "Freeze final manual Wyscout archetype labels if needed",
        ["python", "scripts/02e_freeze_manual_archetype_labels.py"],
        output="data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv",
        run_if_output_missing=True,
    ),
    ReproStep("Build Wyscout team success table", ["python", "scripts/03a_build_wyscout_team_success_table.py"]),
    ReproStep("Build team archetype-composition features", ["python", "scripts/03b_build_team_archetype_composition.py"]),
    ReproStep("Analyze team archetype patterns", ["python", "scripts/03c_analyze_team_archetype_patterns.py"]),
    ReproStep("Model team success from archetypes", ["python", "scripts/03d_model_team_success_from_archetypes.py"]),
    ReproStep("Run team-success robustness checks", ["python", "scripts/03e_validate_team_success_robustness.py"]),
    ReproStep("Build successful squad templates", ["python", "scripts/04a_build_successful_squad_templates.py"]),
    ReproStep("Match available-data players to squad template", ["python", "scripts/04b_match_players_to_squad_template.py"]),
    ReproStep(
        "Validate current/recent player input",
        ["python", "scripts/04d_validate_current_player_input.py"],
        requires_existing_input="data/external/current_players/current_player_features.csv",
    ),
    ReproStep(
        "Match current/recent players to archetypes",
        ["python", "scripts/04e_match_current_players_to_archetypes.py"],
        requires_existing_input="data/external/current_players/current_player_features.csv",
    ),
    ReproStep(
        "Build current/recent player squad",
        ["python", "scripts/04f_build_current_player_squad.py"],
        requires_existing_input="data/processed/current_players/current_players_archetype_matches.csv",
    ),
    ReproStep("Build goalkeeper features", ["python", "scripts/05a_build_goalkeeper_features.py"]),
    ReproStep("Cluster goalkeeper archetypes", ["python", "scripts/05b_cluster_goalkeeper_archetypes.py"]),
    ReproStep("Build tactical formation fit", ["python", "scripts/05c_build_tactical_formation_fit.py"]),
    ReproStep("Prepare coach tactical profile template", ["python", "scripts/05d_prepare_coach_tactical_profile_template.py"]),
    ReproStep("Optional PyTorch appendix experiment", ["python", "scripts/02g_pytorch_autoencoder_clustering_experiment.py"], optional=True),
    ReproStep("Audit final project outputs", ["python", "scripts/99_audit_final_project_outputs.py"]),
    ReproStep("Collect final report assets", ["python", "scripts/99_collect_final_report_assets.py"]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce the final stable project outputs.")
    parser.add_argument("--force", action="store_true", help="Rerun guarded steps even if their output already exists. Does not redownload data by itself.")
    parser.add_argument("--include-optional", action="store_true", help="Run optional appendix experiments such as PyTorch.")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned steps without running them.")
    return parser.parse_args()


def selected_steps(args: argparse.Namespace) -> list[ReproStep]:
    steps = []
    for step in REPRODUCTION_STEPS:
        if step.optional and not args.include_optional:
            continue
        if step.requires_existing_input and not (PROJECT_ROOT / step.requires_existing_input).exists():
            continue
        if step.run_if_output_missing and step.output and (PROJECT_ROOT / step.output).exists() and not args.force:
            continue
        steps.append(step)
    return steps


def run_step(step: ReproStep, dry_run: bool = False) -> None:
    command_text = " ".join(step.command)
    print(f"\n== {step.name} ==")
    print(command_text)
    if dry_run:
        return
    subprocess.run(step.command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    args = parse_args()
    steps = selected_steps(args)
    print("Final reproduction plan")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Steps selected: {len(steps)}")
    print("No download step is included; use --force only to rerun guarded local steps.")
    if not args.include_optional:
        print("Optional PyTorch appendix step is skipped. Pass --include-optional to run it.")
    for step in steps:
        run_step(step, dry_run=args.dry_run)
    print("\nReproduction script complete.")


if __name__ == "__main__":
    main()
