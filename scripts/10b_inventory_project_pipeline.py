import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import (  # noqa: E402
    AUDIT_TABLES_DIR,
    expected_outputs_for_script,
    outputs_exist,
    phase_from_script,
    prepare_full_pipeline_audit_dirs,
    relative,
    write_audit_doc,
)


def expected_inputs_for_script(script_name: str) -> list[str]:
    if script_name.startswith("01") or script_name.startswith("02"):
        return ["data/raw/", "data/processed/wyscout/"]
    if script_name.startswith("03"):
        return ["data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv", "data/processed/wyscout/"]
    if script_name.startswith("04"):
        return ["data/processed/wyscout/player_final_archetypes_labeled_wyscout.csv", "outputs/latest/tables/"]
    if script_name.startswith("05"):
        return ["data/processed/wyscout/", "outputs/latest/tables/"]
    if script_name.startswith("06"):
        return ["data/processed/wyscout/", "outputs/latest/"]
    if script_name.startswith("07"):
        return ["data/raw/wyscout/", "data/processed/wyscout/"]
    if script_name.startswith("08"):
        return ["data/raw/wyscout/", "data/processed/action_value/"]
    if script_name.startswith("09"):
        return ["data/processed/wyscout/team_archetype_composition_wyscout.csv", "outputs/counterfactual_team_building/"]
    if script_name.startswith("99"):
        return ["outputs/latest/", "docs/"]
    return []


def main() -> None:
    prepare_full_pipeline_audit_dirs()
    rows = []
    for path in sorted((PROJECT_ROOT / "scripts").glob("*.py")):
        phase, branch, safety = phase_from_script(path)
        outputs = expected_outputs_for_script(path.name)
        inputs = expected_inputs_for_script(path.name)
        rows.append(
            {
                "script_path": relative(path),
                "script_name": path.name,
                "phase": phase,
                "branch": branch,
                "expected_inputs": "; ".join(inputs),
                "expected_outputs": "; ".join(outputs),
                "outputs_currently_exist": outputs_exist(outputs),
                "estimated_runtime": "unknown",
                "safe_to_rerun": safety,
            }
        )
    inventory = pd.DataFrame(rows)
    inventory.to_csv(AUDIT_TABLES_DIR / "pipeline_script_inventory.csv", index=False)

    doc = "# Pipeline Inventory\n\n"
    doc += f"Scripts inventoried: {len(inventory)}.\n\n"
    doc += "## Scripts By Phase\n\n"
    phase_counts = inventory.groupby(["phase", "branch"], as_index=False).size().sort_values(["phase", "branch"])
    doc += phase_counts.to_markdown(index=False)
    doc += "\n\n## Rerun Safety\n\n"
    doc += inventory.groupby("safe_to_rerun", as_index=False).size().sort_values("size", ascending=False).to_markdown(index=False)
    doc += "\n\nStable report outputs are not modified by this inventory.\n"
    write_audit_doc("PIPELINE_INVENTORY.md", doc)
    print(f"Inventory rows: {len(inventory)}")


if __name__ == "__main__":
    main()
