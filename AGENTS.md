# Project Agent Notes

Use this folder as the project root. Do not create a nested project directory.

## Current Stable Scope

The stable project is complete and should be treated as frozen unless the user explicitly requests a new phase:

- Main data source: Wyscout open event data.
- Main method: 18 frozen Wyscout outfield archetypes.
- Goalkeepers: separate 2-archetype extension.
- Team modelling: team-season archetype composition associated with points per match.
- External validation and future work: StatsBomb, FBref, action-value/xT, counterfactuals, and value-data tooling.

## Guardrails

- Do not rerun clustering or change frozen labels unless explicitly asked.
- Do not change stable model outputs or accepted metrics.
- Do not use betting or odds data.
- Do not delete raw, external, processed, or source data.
- Prefer archiving or `.gitignore` over permanent deletion for generated artifacts.
- Keep final deliverables and final plots intact.

## Useful Current Outputs

- `outputs/final_plots/` is the clean slide/report figure package.
- `outputs/latest/README_LATEST.md` explains the curated local outputs.
- `outputs/deliverables/manifests/` tracks the frozen deliverables bundle.
- `docs/PROJECT_NAVIGATION.md` and `docs/WHAT_TO_USE_FOR_REPORT.md` are the best reader-facing guides.

## Style

- Keep files small and readable.
- Prefer clear pandas code over clever abstractions.
- Add fail-loud checks when assumptions matter.
- Write concise comments that explain why, not obvious mechanics.
