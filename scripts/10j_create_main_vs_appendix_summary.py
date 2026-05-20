import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.full_pipeline_audit import OUTPUTS_DIR, update_final_report_manifest  # noqa: E402


ROWS = [
    {
        "component": "Wyscout event data",
        "role_in_project": "Main source for player actions and archetype discovery.",
        "main_or_appendix": "main",
        "key_result": "Event-level features supported the frozen 18-archetype foundation.",
        "why_in_main_or_appendix": "Most complete action detail available in the project.",
        "caveat": "Open-data sample is historically limited.",
    },
    {
        "component": "18 frozen outfield archetypes",
        "role_in_project": "Main player profile system.",
        "main_or_appendix": "main",
        "key_result": "18 manual labels were stable, interpretable, and reportable.",
        "why_in_main_or_appendix": "Deep-dive granularity tests showed 18 had the best stability/reportability tradeoff.",
        "caveat": "Labels are human interpretations of unsupervised clusters.",
    },
    {
        "component": "2 goalkeeper archetypes",
        "role_in_project": "Separate goalkeeper extension.",
        "main_or_appendix": "main",
        "key_result": "Direct distribution and possession distribution goalkeeper labels were identified.",
        "why_in_main_or_appendix": "Goalkeepers require a separate feature space and are needed for squad construction.",
        "caveat": "Shot-stopping features were unavailable.",
    },
    {
        "component": "Team-composition model",
        "role_in_project": "Tests association between archetype mix and team success.",
        "main_or_appendix": "main",
        "key_result": "Composition models beat mean baseline on 98 domestic team rows.",
        "why_in_main_or_appendix": "This connects player archetypes to team-level interpretation.",
        "caveat": "Association only; not causal proof.",
    },
    {
        "component": "Robustness/null tests",
        "role_in_project": "Stress-test the team-success signal.",
        "main_or_appendix": "main",
        "key_result": "Models remained above shuffled-target null tests.",
        "why_in_main_or_appendix": "Required to avoid overclaiming a small-sample model.",
        "caveat": "Some league-level residuals remain weaker.",
    },
    {
        "component": "Squad templates",
        "role_in_project": "Translate team-success associations into interpretable squad mixes.",
        "main_or_appendix": "main",
        "key_result": "Model-informed template emphasizes possession/fullback/progressor profiles.",
        "why_in_main_or_appendix": "Useful report-facing synthesis of the modelling.",
        "caveat": "Not an optimized or guaranteed best team.",
    },
    {
        "component": "Formation fit",
        "role_in_project": "Check broad role-slot coverage for candidate squads/templates.",
        "main_or_appendix": "main",
        "key_result": "4-3-3 and 4-2-3-1 fit best.",
        "why_in_main_or_appendix": "Completes the squad-construction interpretation.",
        "caveat": "Role-balance diagnostic, not a coach model.",
    },
    {
        "component": "FBref validation/recent-player input",
        "role_in_project": "Larger-scale validation and recent-player approximation.",
        "main_or_appendix": "appendix",
        "key_result": "Scale improved, but feature overlap remained limited.",
        "why_in_main_or_appendix": "Useful validation/current-candidate support, but weaker for archetype discovery.",
        "caveat": "Recent-player matching has only limited overlapping features.",
    },
    {
        "component": "Rich v2 features",
        "role_in_project": "Experimental zone, possession-chain, and richer feature branch.",
        "main_or_appendix": "appendix",
        "key_result": "Competitive but did not decisively replace the stable method.",
        "why_in_main_or_appendix": "Better suited as future-work evidence.",
        "caveat": "More complex and not clearly cleaner than the stable 18.",
    },
    {
        "component": "Action-value/xT soft profiles",
        "role_in_project": "Advanced extension that values actions rather than only counting them.",
        "main_or_appendix": "appendix",
        "key_result": "Soft profiles improved team-success association, but hard clusters overlapped.",
        "why_in_main_or_appendix": "Strong appendix/future-app idea, not a replacement for the main hard archetypes.",
        "caveat": "Per90 rankings require reliability filters.",
    },
    {
        "component": "30-archetype branch",
        "role_in_project": "Granularity experiment for more detailed scouting profiles.",
        "main_or_appendix": "appendix",
        "key_result": "Potentially useful for a future scouting app, less stable for the report.",
        "why_in_main_or_appendix": "18 remained the best course-report choice.",
        "caveat": "45/60 became too fragmented.",
    },
    {
        "component": "Counterfactual team-building lab",
        "role_in_project": "Model-based profile-gap and recommendation simulator.",
        "main_or_appendix": "appendix",
        "key_result": "Useful for exploring missing profiles, but extrapolation risk is common.",
        "why_in_main_or_appendix": "No causal or market-feasibility basis.",
        "caveat": "Recommendations are simulations, not transfer guarantees.",
    },
    {
        "component": "Analogue-supported recommendations",
        "role_in_project": "Reality check for counterfactual recommendations against observed successful teams.",
        "main_or_appendix": "appendix",
        "key_result": "A small subset of recommendations gained high confidence; many were downgraded.",
        "why_in_main_or_appendix": "Makes future-work recommendations more honest.",
        "caveat": "Analogue support is descriptive, not causal proof.",
    },
]


def main() -> None:
    table = pd.DataFrame(ROWS)
    output_csv = OUTPUTS_DIR / "final_report" / "tables" / "main_results_vs_appendix.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    doc = "# Main Results vs Appendix Experiments\n\n"
    doc += "This table defines what belongs in the main report narrative and what should be treated as appendix or future-work material.\n\n"
    doc += table.to_markdown(index=False)
    doc += "\n"
    doc_path = PROJECT_ROOT / "docs" / "MAIN_RESULTS_VS_APPENDIX.md"
    doc_path.write_text(doc, encoding="utf-8")

    update_final_report_manifest(
        [
            {
                "category": "report_polish",
                "asset_type": "table",
                "filename": output_csv.name,
                "required": True,
                "status": "copied",
                "source_path": str(output_csv),
                "destination_path": str(output_csv),
            },
            {
                "category": "report_polish",
                "asset_type": "report",
                "filename": doc_path.name,
                "required": True,
                "status": "copied",
                "source_path": str(doc_path),
                "destination_path": str(doc_path),
            },
        ]
    )
    print(f"Main-vs-appendix rows created: {len(table)}")


if __name__ == "__main__":
    main()
