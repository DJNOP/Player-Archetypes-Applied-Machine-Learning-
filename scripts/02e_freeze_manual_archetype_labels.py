import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering import scale_features  # noqa: E402
from src.clustering_experiments import prepare_experiment_data  # noqa: E402
from src.config import (  # noqa: E402
    DOCS_DIR,
    FBREF_PLAYER_SEASON_FEATURES_PATH,
    LATEST_FIGURES_DIR,
    LATEST_REPORTS_DIR,
    LATEST_TABLES_DIR,
    OUTPUTS_DIR,
    TABLES_DIR,
    WYSCOUT_PROCESSED_DATA_DIR,
)
from src.manual_archetype_labels import (  # noqa: E402
    apply_manual_labels,
    build_manual_label_mapping,
    validate_manual_label_mapping,
)


SOURCE_FINAL_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_wyscout.csv"
LABELED_OUTPUT_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_final_archetypes_labeled_wyscout.csv"
ALL_FEATURES_PATH = WYSCOUT_PROCESSED_DATA_DIR / "player_features_wyscout_all_competitions.csv"
PROFILE_DIR = DOCS_DIR / "archetype_profiles_final"
FINAL_DECISION_PATH = DOCS_DIR / "FINAL_ARCHETYPE_FOUNDATION_DECISION.md"
FBREF_APPENDIX_PATH = DOCS_DIR / "FBREF_VALIDATION_APPENDIX.md"

MIN_MINUTES = 450
FEATURE_SET = "action_only"


def main() -> None:
    for path in [WYSCOUT_PROCESSED_DATA_DIR, LATEST_TABLES_DIR, LATEST_FIGURES_DIR, LATEST_REPORTS_DIR, DOCS_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)

    final_players = load_required_csv(SOURCE_FINAL_PATH)
    mapping = build_manual_label_mapping()
    validate_manual_label_mapping(mapping)
    labeled = apply_manual_labels(final_players, mapping)
    labeled.to_csv(LABELED_OUTPUT_PATH, index=False)
    mapping.to_csv(LATEST_TABLES_DIR / "final_manual_archetype_label_mapping.csv", index=False)

    feature_matrix, feature_columns = build_feature_matrix_for_labeled_rows(labeled)
    zscores = build_or_load_zscores(mapping)
    summary = build_final_summary(labeled, zscores)
    top_players = build_top_players(labeled)

    summary.to_csv(LATEST_TABLES_DIR / "final_wyscout_archetype_summary.csv", index=False)
    top_players.to_csv(LATEST_TABLES_DIR / "final_wyscout_archetype_top_players.csv", index=False)
    zscores.to_csv(LATEST_TABLES_DIR / "final_wyscout_archetype_feature_zscores.csv", index=False)

    save_figures(labeled, feature_matrix, feature_columns, zscores)
    write_final_profiles(labeled, summary, top_players, zscores)

    fbref_summary = build_fbref_validation_summary()
    pytorch_summary = build_pytorch_validation_summary()
    fbref_summary.to_csv(LATEST_TABLES_DIR / "fbref_validation_summary.csv", index=False)
    pytorch_summary.to_csv(LATEST_TABLES_DIR / "pytorch_validation_summary.csv", index=False)
    write_fbref_appendix(fbref_summary, pytorch_summary)
    write_final_decision(summary)

    # Keep the two decision docs visible in the latest folder as well as docs/.
    (LATEST_REPORTS_DIR / FBREF_APPENDIX_PATH.name).write_text(
        FBREF_APPENDIX_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (LATEST_REPORTS_DIR / FINAL_DECISION_PATH.name).write_text(
        FINAL_DECISION_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )

    print("Manual Wyscout archetype label freeze complete.\n")
    print(f"Rows preserved: {len(final_players)} -> {len(labeled)}")
    print(f"Final Wyscout archetypes: {labeled['final_archetype_id'].nunique()}")
    print(f"Manual labels: {labeled['final_manual_label'].nunique()}")
    print(f"Saved labeled output: {LABELED_OUTPUT_PATH}")
    print(f"Latest tables: {LATEST_TABLES_DIR}")
    print(f"Latest figures: {LATEST_FIGURES_DIR}")
    print(f"Final profiles: {PROFILE_DIR}")
    print(f"Final decision: {FINAL_DECISION_PATH}")


def load_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input: {path}")
    return pd.read_csv(path)


def build_feature_matrix_for_labeled_rows(labeled: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if not ALL_FEATURES_PATH.exists():
        feature_columns = infer_action_feature_columns(labeled)
        return labeled[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0), feature_columns

    raw = pd.read_csv(ALL_FEATURES_PATH)
    players, feature_matrix, feature_columns = prepare_experiment_data(
        raw,
        min_minutes=MIN_MINUTES,
        feature_set=FEATURE_SET,
        exclude_goalkeepers=True,
    )
    if "row_key" not in players.columns or "row_key" not in labeled.columns:
        feature_columns = infer_action_feature_columns(labeled)
        return labeled[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0), feature_columns

    aligned = labeled[["row_key"]].merge(
        players[["row_key"]].reset_index().rename(columns={"index": "feature_index"}),
        on="row_key",
        how="left",
        validate="one_to_one",
    )
    if aligned["feature_index"].isna().any():
        feature_columns = infer_action_feature_columns(labeled)
        return labeled[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0), feature_columns

    aligned_matrix = feature_matrix.loc[aligned["feature_index"].astype(int)].reset_index(drop=True)
    return aligned_matrix, feature_columns


def infer_action_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {
        "height",
        "weight",
        "age_at_competition_midpoint",
        "player_id",
        "wyId",
        "shortName",
        "fullName",
        "firstName",
        "middleName",
        "lastName",
        "team_id",
        "team_name",
        "team_official_name",
        "role_name",
        "foot",
        "birthDate",
        "birthArea_name",
        "passportArea_name",
        "competition",
        "row_key",
        "final_archetype_id",
        "final_manual_label",
        "label_status",
        "suggested_label",
    }
    columns = []
    for column in df.columns:
        lower = column.lower()
        if column in excluded or any(token in lower for token in ["pca_", "archetype", "cluster"]):
            continue
        if lower.endswith("_per90") or lower.endswith("_rate") or lower.endswith("_share") or lower in {
            "pass_accuracy",
            "goal_conversion",
            "crossing_intensity",
            "shooting_intensity",
            "duel_intensity",
            "defensive_activity_p90",
            "ball_winning_p90",
            "creative_activity_p90",
        }:
            values = pd.to_numeric(df[column], errors="coerce")
            if values.notna().any() and values.nunique(dropna=True) > 1:
                columns.append(column)
    if not columns:
        raise ValueError("Could not infer action feature columns for final Wyscout output.")
    return columns


def build_or_load_zscores(mapping: pd.DataFrame) -> pd.DataFrame:
    source = TABLES_DIR / "final_archetype_feature_zscores.csv"
    if not source.exists():
        raise FileNotFoundError(f"Missing final archetype z-score source: {source}")
    zscores = pd.read_csv(source)
    zscores = zscores.merge(mapping, on="final_archetype_id", how="left", validate="many_to_one")
    if zscores["final_manual_label"].isna().any():
        raise ValueError("Some z-score rows are missing final manual labels.")
    return zscores[
        [
            "final_archetype_id",
            "final_manual_label",
            "label_status",
            "feature",
            "cluster_mean",
            "global_mean",
            "z_score",
        ]
    ]


def build_final_summary(labeled: pd.DataFrame, zscores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for archetype_id, group in labeled.groupby("final_archetype_id"):
        z = zscores[zscores["final_archetype_id"] == archetype_id]
        high = z.sort_values("z_score", ascending=False).head(8)["feature"].tolist()
        low = z.sort_values("z_score", ascending=True).head(8)["feature"].tolist()
        rows.append(
            {
                "final_archetype_id": archetype_id,
                "final_manual_label": group["final_manual_label"].iloc[0],
                "label_status": group["label_status"].iloc[0],
                "role_group": mode_value(group, "macro_role_group"),
                "player_count": int(len(group)),
                "unique_players": int(group["player_id"].nunique()) if "player_id" in group.columns else int(len(group)),
                "avg_minutes": round(float(pd.to_numeric(group["minutes"], errors="coerce").mean()), 1),
                "most_common_role_name": mode_value(group, "role_name"),
                "avg_height": mean_value(group, "height"),
                "avg_weight": mean_value(group, "weight"),
                "avg_age": mean_value(group, "age_at_competition_midpoint"),
                "most_common_foot": mode_value(group, "foot"),
                "top_high_features": ", ".join(high),
                "top_low_features": ", ".join(low),
                "short_interpretation": interpret_from_features(group["final_manual_label"].iloc[0], high, low),
            }
        )
    return pd.DataFrame(rows).sort_values(["role_group", "final_archetype_id"])


def build_top_players(labeled: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    rows = []
    for archetype_id, group in labeled.groupby("final_archetype_id"):
        group = group.sort_values("minutes", ascending=False).head(top_n)
        for rank, (_, row) in enumerate(group.iterrows(), start=1):
            rows.append(
                {
                    "final_archetype_id": archetype_id,
                    "final_manual_label": row["final_manual_label"],
                    "label_status": row["label_status"],
                    "rank_by_minutes": rank,
                    "player_id": row.get("player_id"),
                    "shortName": row.get("shortName"),
                    "fullName": row.get("fullName"),
                    "team_name": row.get("team_name"),
                    "competition": row.get("competition"),
                    "role_name": row.get("role_name"),
                    "minutes": row.get("minutes"),
                }
            )
    return pd.DataFrame(rows).sort_values(["final_archetype_id", "rank_by_minutes"])


def save_figures(
    labeled: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    feature_columns: list[str],
    zscores: pd.DataFrame,
) -> None:
    plot_pca_scatter(labeled, feature_matrix, LATEST_FIGURES_DIR / "final_wyscout_archetype_pca_scatter.png")
    plot_feature_heatmap(zscores, LATEST_FIGURES_DIR / "final_wyscout_archetype_feature_heatmap.png")
    plot_role_composition(labeled, LATEST_FIGURES_DIR / "final_wyscout_archetype_role_composition.png")
    plot_physical_profiles(labeled, LATEST_FIGURES_DIR / "final_wyscout_archetype_physical_profiles.png")


def plot_pca_scatter(labeled: pd.DataFrame, feature_matrix: pd.DataFrame, path: Path) -> None:
    if {"pca_1", "pca_2"}.issubset(labeled.columns):
        coords = labeled[["pca_1", "pca_2"]].to_numpy()
    else:
        scaled, _ = scale_features(feature_matrix)
        coords = PCA(n_components=2, random_state=42).fit_transform(scaled)
    labels = labeled["final_manual_label"].astype(str)
    codes, uniques = pd.factorize(labels)
    fig, axis = plt.subplots(figsize=(12, 8))
    scatter = axis.scatter(coords[:, 0], coords[:, 1], c=codes, cmap="tab20", s=18, alpha=0.78, linewidths=0.1, edgecolors="white")
    axis.set_title("Final Wyscout Manual Archetypes: PCA View")
    axis.set_xlabel("PCA 1")
    axis.set_ylabel("PCA 2")
    handles, _ = scatter.legend_elements(num=min(len(uniques), 18))
    axis.legend(handles, uniques[: len(handles)], title="Manual label", fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_feature_heatmap(zscores: pd.DataFrame, path: Path) -> None:
    top_features = (
        zscores.assign(abs_z=lambda df: df["z_score"].abs())
        .sort_values("abs_z", ascending=False)
        .drop_duplicates("feature")
        .head(35)["feature"]
        .tolist()
    )
    pivot = (
        zscores[zscores["feature"].isin(top_features)]
        .pivot(index="feature", columns="final_manual_label", values="z_score")
        .loc[top_features]
    )
    fig, axis = plt.subplots(figsize=(14, 10))
    image = axis.imshow(pivot.values, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto")
    axis.set_xticks(range(len(pivot.columns)))
    axis.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=6)
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels(pivot.index, fontsize=8)
    axis.set_title("Final Wyscout Archetype Feature Z-Scores")
    fig.colorbar(image, ax=axis, label="z-score")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_role_composition(labeled: pd.DataFrame, path: Path) -> None:
    table = pd.crosstab(labeled["final_manual_label"], labeled["role_name"])
    table = table.div(table.sum(axis=1), axis=0)
    fig, axis = plt.subplots(figsize=(13, 7))
    bottom = np.zeros(len(table))
    x = np.arange(len(table.index))
    colors = plt.cm.Set2(np.linspace(0, 1, len(table.columns)))
    for color, role in zip(colors, table.columns):
        axis.bar(x, table[role], bottom=bottom, color=color, label=role)
        bottom += table[role].values
    axis.set_xticks(x)
    axis.set_xticklabels(table.index, rotation=45, ha="right", fontsize=6)
    axis.set_ylabel("Share")
    axis.set_title("Final Wyscout Archetype Role Composition")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_physical_profiles(labeled: pd.DataFrame, path: Path) -> None:
    summary = (
        labeled.groupby(["final_manual_label", "macro_role_group"])
        .agg(
            player_count=("player_id", "size"),
            average_height=("height", "mean"),
            average_weight=("weight", "mean"),
            average_age=("age_at_competition_midpoint", "mean"),
        )
        .reset_index()
    )
    role_colors = {"attacker": "#d95f02", "midfielder": "#1b9e77", "defender": "#7570b3"}
    fig, axis = plt.subplots(figsize=(10, 7))
    for role_group, group in summary.groupby("macro_role_group"):
        axis.scatter(
            group["average_height"],
            group["average_weight"],
            s=group["player_count"] * 4,
            alpha=0.72,
            label=role_group,
            color=role_colors.get(role_group, "#666666"),
            edgecolors="white",
            linewidths=0.7,
        )
        for _, row in group.iterrows():
            axis.text(row["average_height"] + 0.1, row["average_weight"] + 0.1, compact_label(row["final_manual_label"]), fontsize=6)
    axis.set_title("Final Wyscout Archetype Physical Profiles")
    axis.set_xlabel("Average height")
    axis.set_ylabel("Average weight")
    axis.legend(title="Role group")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_final_profiles(
    labeled: pd.DataFrame,
    summary: pd.DataFrame,
    top_players: pd.DataFrame,
    zscores: pd.DataFrame,
) -> None:
    for old in PROFILE_DIR.glob("*.md"):
        old.unlink()
    for _, row in summary.sort_values(["role_group", "final_archetype_id"]).iterrows():
        archetype_id = row["final_archetype_id"]
        label = row["final_manual_label"]
        tops = top_players[top_players["final_archetype_id"] == archetype_id].sort_values("rank_by_minutes")
        high = zscores[zscores["final_archetype_id"] == archetype_id].sort_values("z_score", ascending=False).head(8)
        low = zscores[zscores["final_archetype_id"] == archetype_id].sort_values("z_score", ascending=True).head(8)
        content = f"""# {label}

## Identity

- final_archetype_id: {archetype_id}
- final_manual_label: {label}
- label_status: {row['label_status']}
- role group: {row['role_group']}
- number of players: {int(row['player_count'])}

## Top Players by Minutes

{format_top_players(tops)}

## Top High Features

{format_feature_rows(high)}

## Top Low Features

{format_feature_rows(low)}

## Physical Profile

- Average height: {row['avg_height']}
- Average weight: {row['avg_weight']}
- Average age: {row['avg_age']}
- Most common foot: {row['most_common_foot']}

## Football Interpretation

{row['short_interpretation']}

## Caveats

- This is an event-action archetype from Wyscout player-team-competition rows.
- Physical variables are used for interpretation only, not as clustering input.
- Nationality and country fields are not clustering inputs.
- The label is manually frozen, but the cluster remains an analytical simplification of continuous player roles.
"""
        (PROFILE_DIR / f"{archetype_id}.md").write_text(content, encoding="utf-8")


def build_fbref_validation_summary() -> pd.DataFrame:
    rows = []
    if FBREF_PLAYER_SEASON_FEATURES_PATH.exists():
        fbref = pd.read_csv(FBREF_PLAYER_SEASON_FEATURES_PATH)
        filtered = fbref[
            (pd.to_numeric(fbref.get("minutes"), errors="coerce").fillna(0) >= 900)
            & (~fbref.get("pos", pd.Series("", index=fbref.index)).fillna("").astype(str).str.contains("GK", case=False))
        ]
        rows.extend(
            [
                {"metric": "player_season_rows", "value": len(fbref), "notes": "FBref Big 5 processed table"},
                {"metric": "rows_after_900_min_non_gk_filter", "value": len(filtered), "notes": "Validation-scale filtered sample"},
                {"metric": "unique_players_after_filter", "value": filtered["player"].nunique() if "player" in filtered.columns else "", "notes": "Unique player names after filter"},
                {"metric": "main_archetype_source", "value": "no", "notes": "FBref is validation only"},
            ]
        )

    feature_groups = load_recent_table("fbref_clustering_feature_groups.csv")
    if feature_groups is not None and not feature_groups.empty:
        counts = feature_groups.groupby("feature_group")["feature"].apply(lambda s: int(s.fillna("").ne("").sum()))
        for group, count in counts.items():
            rows.append({"metric": f"feature_group_{group}", "value": int(count), "notes": "Recovered FBref clustering feature group count"})

    results = load_recent_table("fbref_clustering_experiment_results.csv")
    if results is not None and not results.empty:
        candidates = results[results["warning"].fillna("") == ""].copy()
        if candidates.empty:
            candidates = results.copy()
        best = candidates.sort_values(["silhouette_score", "stability_ari", "davies_bouldin_score"], ascending=[False, False, True]).iloc[0]
        rows.extend(
            [
                {"metric": "best_classical_method", "value": best.get("method"), "notes": f"mode={best.get('mode')}, role_group={best.get('role_group')}, k={int(best.get('k'))}"},
                {"metric": "best_classical_silhouette", "value": round(float(best.get("silhouette_score")), 4), "notes": "Broad role-aware clusters exist at larger scale"},
            ]
        )
    rows.append({"metric": "validation_conclusion", "value": "historical_validation_only", "notes": "More rows did not solve missing advanced possession/carrying values"})
    return pd.DataFrame(rows)


def build_pytorch_validation_summary() -> pd.DataFrame:
    results = load_recent_table("pytorch_autoencoder_clustering_results.csv")
    rows = [{"metric": "main_method", "value": "no", "notes": "PyTorch remains optional appendix experiment"}]
    if results is not None and not results.empty:
        ok = results[results["status"] == "ok"].copy() if "status" in results.columns else results.copy()
        if not ok.empty:
            best = ok.sort_values("silhouette_score", ascending=False).iloc[0]
            rows.extend(
                [
                    {"metric": "best_latent_dim", "value": int(best.get("latent_dim")), "notes": "Best autoencoder validation setup"},
                    {"metric": "best_method", "value": best.get("method"), "notes": f"k={int(best.get('k'))}"},
                    {"metric": "best_silhouette", "value": round(float(best.get("silhouette_score")), 4), "notes": "Improved headline silhouette, harder interpretation"},
                    {"metric": "smallest_cluster_size", "value": int(best.get("smallest_cluster_size")), "notes": "Fragmentation check"},
                    {"metric": "cluster_size_ratio", "value": round(float(best.get("cluster_size_ratio")), 3), "notes": "Fragmentation check"},
                ]
            )
    rows.append({"metric": "validation_conclusion", "value": "optional_only", "notes": "Not adopted as the main archetype method"})
    return pd.DataFrame(rows)


def load_recent_table(filename: str) -> pd.DataFrame | None:
    latest = LATEST_TABLES_DIR / filename
    if latest.exists():
        return pd.read_csv(latest)
    archive_root = OUTPUTS_DIR / "archive"
    if not archive_root.exists():
        return None
    for archive_dir in sorted([p for p in archive_root.iterdir() if p.is_dir()], reverse=True):
        path = archive_dir / "tables" / filename
        if path.exists():
            return pd.read_csv(path)
    return None


def write_fbref_appendix(fbref_summary: pd.DataFrame, pytorch_summary: pd.DataFrame) -> None:
    report = f"""# FBref Validation Appendix

## Role

FBref is retained as a validation and appendix dataset, not as the main player-archetype source.

## Scale Advantage

- FBref Big 5 player-season rows: {metric_value(fbref_summary, 'player_season_rows')}
- Rows after 900-minute non-goalkeeper filtering: {metric_value(fbref_summary, 'rows_after_900_min_non_gk_filter')}
- Unique players after filtering: {metric_value(fbref_summary, 'unique_players_after_filter')}

This scale is useful for checking whether broad role-aware clusters also appear in a larger historical aggregate dataset.

## Advanced Feature Limitation

The Phase 2.10 repair recovered the advanced FBref table structures, but many detailed player-level values are blank in the downloaded FBref HTML. In the final clustering feature matrix, possession/carrying contributes 0 usable features.

## What FBref Validates

- Larger-scale role-aware clustering is technically possible.
- More rows alone did not solve feature quality.
- The best classical validation setup was {metric_value(fbref_summary, 'best_classical_method')} with silhouette {metric_value(fbref_summary, 'best_classical_silhouette')}.
- PyTorch was tested as an appendix experiment, not adopted as the main method.

## Why Wyscout Remains Main

Wyscout provides event-level action features that are more complete for football archetype definitions. The final 18 archetypes are therefore Wyscout event-based archetypes.

## PyTorch Appendix

PyTorch best validation silhouette: {metric_value(pytorch_summary, 'best_silhouette')}. It improved the headline metric, but it remains optional because interpretability is weaker and the underlying FBref feature set is incomplete.

Detailed summaries:

- `outputs/latest/tables/fbref_validation_summary.csv`
- `outputs/latest/tables/pytorch_validation_summary.csv`
"""
    FBREF_APPENDIX_PATH.write_text(report, encoding="utf-8")


def write_final_decision(summary: pd.DataFrame) -> None:
    report = f"""# Final Archetype Foundation Decision

## Decision

The main player-archetype dataset is Wyscout.

## Final Foundation

- Main dataset: Wyscout public event data
- Final archetypes: {len(summary)} Wyscout event-based archetypes
- Physical variables: used for interpretation only, not clustering input
- Nationality/country: not used for clustering
- Betting/odds: not used
- FBref role: larger historical validation only
- PyTorch role: optional experiment only

## Reason

Wyscout event-level actions are more complete for football archetypes than the current FBref aggregate tables. FBref has much larger scale, but the recovered advanced stat pages have many blank player-level values, especially for possession/carrying.

## Ready For Phase 3

Yes. The player-archetype foundation is frozen and ready for Phase 3 team-composition modelling: aggregate final Wyscout archetype shares/counts by team and competition, then model team success.
"""
    FINAL_DECISION_PATH.write_text(report, encoding="utf-8")


def metric_value(df: pd.DataFrame, metric: str) -> object:
    match = df[df["metric"] == metric]
    if match.empty:
        return "not available"
    return match["value"].iloc[0]


def mode_value(df: pd.DataFrame, column: str) -> object:
    if column not in df.columns:
        return ""
    values = df[column].dropna()
    if values.empty:
        return ""
    return values.value_counts().index[0]


def mean_value(df: pd.DataFrame, column: str) -> float | str:
    if column not in df.columns:
        return ""
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        return ""
    return round(float(values.mean()), 2)


def interpret_from_features(label: str, high_features: list[str], low_features: list[str]) -> str:
    high = ", ".join(high_features[:4])
    low = ", ".join(low_features[:3])
    return (
        f"{label} profiles are identified by relatively high {high}. "
        f"They are comparatively lower on {low}. This should be read as an event-profile description, not a rigid position."
    )


def format_top_players(top_players: pd.DataFrame) -> str:
    rows = []
    for _, row in top_players.iterrows():
        rows.append(
            f"{int(row['rank_by_minutes'])}. {row.get('shortName')} - {row.get('team_name')} "
            f"({row.get('competition')}), {float(row.get('minutes')):.0f} minutes"
        )
    return "\n".join(rows) if rows else "_No player rows available._"


def format_feature_rows(features: pd.DataFrame) -> str:
    rows = []
    for _, row in features.iterrows():
        rows.append(f"- `{row['feature']}`: z={float(row['z_score']):.2f}")
    return "\n".join(rows) if rows else "_No feature rows available._"


def compact_label(label: str) -> str:
    words = str(label).split()
    return " ".join(words[:2])


if __name__ == "__main__":
    main()
