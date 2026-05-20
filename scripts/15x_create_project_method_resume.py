from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.latest_outputs import LATEST_REPORTS_DIR, append_latest_manifest, ensure_latest_dirs, manifest_row  # noqa: E402


DOCS_DIR = PROJECT_ROOT / "docs" / "deliverables"
METHOD_DOC = DOCS_DIR / "PROJECT_METHOD_RESUME.md"
METHOD_REPORT = LATEST_REPORTS_DIR / "PROJECT_METHOD_RESUME.md"
SPEAKING_DOC = DOCS_DIR / "PRESENTATION_SPEAKING_NOTES.md"
SPEAKING_REPORT = LATEST_REPORTS_DIR / "PRESENTATION_SPEAKING_NOTES.md"
SNIPPETS_DOC = DOCS_DIR / "METHOD_WORDING_SNIPPETS.md"
SNIPPETS_REPORT = LATEST_REPORTS_DIR / "METHOD_WORDING_SNIPPETS.md"


METHOD_TEXT = """# Project Method Resume

## Question

The project asks whether event-derived player profiles can describe football
roles in an interpretable way, and whether a team's mix of those profiles is
associated with team success.

## Data

The main source is Wyscout open event data. The raw rows are football actions,
but the main modelling table is built after aggregation. Outfield players are
represented as player-team-competition/season snapshots, such as Lionel Messi
(Barcelona, 2017/18). Teams are represented as team-competition/season
snapshots, such as Manchester City (Premier League 2017/18).

## Features

Events are aggregated into tabular player features: passing volume and accuracy,
shooting, goals, dribbles, duels, defensive actions, recoveries, clearances,
crossing, long passing, and related per90/ratio features.

## Clustering

The main method clusters outfield player snapshots, then freezes 18 Wyscout
archetype labels. These labels are human-readable interpretations of
unsupervised clusters, not official positions. Goalkeepers are clustered
separately because their data and role are different.

## Why 18 Archetypes

The 18-archetype setup was kept because it balances interpretability and
granularity. Larger/richer branches added detail, but they were harder to
interpret or not robust enough to replace the stable method.

## Team-Success Modelling

Player archetype minutes are aggregated into team-season composition features.
The team model predicts/explains points per match using cross-validation,
especially Leave-One-Competition-Out validation. The model beats a simple
baseline, but this is association analysis rather than causal proof.

## Robustness and Extensions

Robustness checks, null tests, and branch comparisons support the stable
Wyscout method. StatsBomb is used as external event-data validation. FBref
supports scale and current-player matching. Action-value/xT soft profiles are
a strong appendix direction, but not the main hard-archetype method.

## Limitations

The sample of domestic team-season rows is small. Archetype labels are
interpretations of clusters. Public goalkeeper data lacks shot-stopping quality.
The team model does not prove causality, transfer feasibility, coaching effects,
or guaranteed future performance.
"""


SPEAKING_TEXT = """# Presentation Speaking Notes

## Data Overview

The project starts from Wyscout event data. Each raw row is an action: a pass,
shot, duel, tackle, clearance, interception, cross, and so on. We do not cluster
raw events directly. We first aggregate them into player snapshots.

## Pipeline

The pipeline is: raw events, player features, frozen player archetypes, team
composition, team-success model, then squad and role-balance interpretation.
The main unit for clustering is a player-team-season snapshot.

## Named-Player Archetype Map

This plot is a 2D PCA summary. The labels are examples, not the whole dataset.
When I say Messi or Ronaldo here, I mean their specific team-season snapshot in
the data, not their whole career.

## Archetype Feature Profiles

The heatmap explains what makes each archetype different. For example, one
profile may stand out for shooting and attacking duels, while another stands
out for passing and possession security.

## Top vs Bottom Team Differences

This compares stronger and weaker teams by archetype composition. It is a
descriptive association: it shows patterns in the data, not a claim that simply
adding one profile causes success.

## Model Beats Baseline

The team model predicts points per match better than a mean baseline under
Leave-One-Competition-Out validation. This supports the idea that archetype
composition contains useful team-level information.

## Predicted vs Actual

Each point is a team-season. The diagonal is perfect prediction. Labelled teams
are the largest residuals, which helps show where the model struggles.

## Squad / Formation / Goalkeepers

The squad template is a role-balance diagnostic. Formation fit is also a
role-slot diagnostic, not a tactical model. Goalkeepers are shown separately
because public data does not include enough shot-stopping detail.

## Appendix: StatsBomb Validation

StatsBomb gives an external event-data check. Enhanced feature mapping improved
the validation, but StatsBomb is still validation rather than a replacement for
the Wyscout training source.

## Appendix: Action-Value / xT

Action value asks not just how often a player acts, but how much threat their
actions add. It is promising, especially for soft profiles, but it stays as an
advanced appendix rather than replacing the main method.
"""


SNIPPETS_TEXT = """# Method Wording Snippets

## One-Sentence Project Summary

This project uses Wyscout event data to learn interpretable football player
archetypes and test whether team archetype composition is associated with team
success.

## Data Description

The raw data is event-based, with one row per football action. For modelling, I
aggregate those events into player-team-season snapshots and team-season
snapshots.

## Feature Engineering

Player features summarize passing, shooting, duels, defending, progression,
crossing, and related per90 or ratio measures.

## Clustering

The main clustering unit is an outfield player snapshot. The final method uses
18 frozen Wyscout archetypes, with goalkeepers handled separately.

## Team Modelling

Team models use minutes-weighted archetype composition features to model points
per match. The validation is cross-validated and association-based.

## Validation

The stable method is checked with robustness tests, null tests, external
StatsBomb validation, and appendix comparisons against richer features and
action-value profiles.

## Limitations Paragraph

The results should be read as interpretable associations, not causal proof.
Players and teams are snapshots, not permanent identities. Public data limits
goalkeeper and tracking context, and no transfer-market feasibility or coaching
effects are modelled.
"""


def write_pair(doc_path: Path, report_path: Path, text: str) -> None:
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_latest_dirs()
    doc_path.write_text(text, encoding="utf-8")
    report_path.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_latest_dirs()
    write_pair(METHOD_DOC, METHOD_REPORT, METHOD_TEXT)
    write_pair(SPEAKING_DOC, SPEAKING_REPORT, SPEAKING_TEXT)
    write_pair(SNIPPETS_DOC, SNIPPETS_REPORT, SNIPPETS_TEXT)
    append_latest_manifest(
        [
            manifest_row(METHOD_DOC, METHOD_REPORT, "md", "method_explanation", "Concise project method resume.", "Presentation-friendly summary."),
            manifest_row(SPEAKING_DOC, SPEAKING_REPORT, "md", "presentation_notes", "Slide-by-slide speaking notes.", "Avoids causal overclaiming."),
            manifest_row(SNIPPETS_DOC, SNIPPETS_REPORT, "md", "wording_snippets", "Reusable report wording snippets.", "Use with project caveats."),
        ]
    )
    print("Project method resume, speaking notes, and wording snippets created.")


if __name__ == "__main__":
    main()

