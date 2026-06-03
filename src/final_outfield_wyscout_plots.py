from __future__ import annotations

import shutil
import json
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.colors import to_rgba
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

from src.config import DATA_DIR, DOCS_DIR, OUTPUTS_DIR, PROJECT_ROOT
from src.labeling_helpers import add_player_snapshot_labels, add_team_snapshot_labels, decode_escaped_unicode, normalize_name
from src.plot_style import PALETTE, ROLE_COLORS, SLIDE_SIZE, add_title, repel_annotations, set_project_plot_style, short_feature_label, wrap_text
from src.squad_templates import ARCHETYPE_ROLE_DETAILS
from src.tactical_fit import FORMATION_SLOTS
from src.team_composition import select_model_feature_columns
from src.team_success_models import get_team_success_models, regression_metrics


OUT_ROOT = OUTPUTS_DIR / "final_wyscout_outfield"
PNG_DIR = OUT_ROOT / "png"
PDF_DIR = OUT_ROOT / "pdf"
SVG_DIR = OUT_ROOT / "svg"
PRESENTATION_CLEAN_DIR = OUT_ROOT / "presentation_clean"
TABLES_DIR = OUT_ROOT / "tables"
MANIFESTS_DIR = OUT_ROOT / "manifests"
MANIFEST_PATH = MANIFESTS_DIR / "final_wyscout_outfield_manifest.csv"

LOCAL_ARCHIVE_ROOT = PROJECT_ROOT / "local_archive" / "final_outfield_cleanup"
LEGACY_FINAL_PLOTS = OUTPUTS_DIR / "final_plots"

WYSCOUT_PLAYERS = DATA_DIR / "processed" / "wyscout" / "player_final_archetypes_labeled_wyscout.csv"
TEAM_COMPOSITION = DATA_DIR / "processed" / "wyscout" / "team_archetype_composition_wyscout.csv"
STABLE_METRICS = OUTPUTS_DIR / "latest" / "manifests" / "stable_metrics_snapshot.csv"
WYSCOUT_EXTERNAL = DATA_DIR / "external" / "wyscout"
WYSCOUT_EVENTS_DIR = WYSCOUT_EXTERNAL / "events"
WYSCOUT_PLAYERS_JSON = WYSCOUT_EXTERNAL / "players.json"
WYSCOUT_TEAMS_JSON = WYSCOUT_EXTERNAL / "teams.json"

SOURCE_SCRIPT = "scripts/21_build_final_outfield_wyscout_outputs.py"
ROLE_ORDER = ["attacker", "midfielder", "defender"]

FEATURE_FAMILIES: OrderedDict[str, list[str]] = OrderedDict(
    [
        ("Passing", ["passes_per90", "accurate_passes_per90", "pass_accuracy", "long_passes_per90"]),
        ("Attacking / creation", ["key_passes_per90", "assists_per90", "shots_per90", "goals_per90", "goal_conversion"]),
        ("Defending", ["tackles_per90", "interceptions_per90", "clearances_per90", "recoveries_per90", "defensive_activity_p90"]),
        ("Duels / aerial", ["duels_per90", "duels_won_per90", "duel_win_rate", "offensive_duel_share", "defensive_duel_share"]),
        ("Progression / activity", ["total_actions_per90", "creative_activity_p90", "ball_winning_p90", "crossing_intensity", "shooting_intensity"]),
        ("Context", ["appearances", "minutes"]),
    ]
)

SIMPLIFIED_FEATURES = [
    "passes_per90",
    "key_passes_per90",
    "shots_per90",
    "goals_per90",
    "tackles_per90",
    "interceptions_per90",
    "clearances_per90",
    "duels_per90",
    "creative_activity_p90",
    "ball_winning_p90",
]

REPORT_NAMED_PLAYERS = [
    ("messi", "Messi", "Barcelona"),
    ("de bruyne", "De Bruyne", "Manchester City"),
    ("salah", "Salah", "Liverpool"),
    ("kane", "Kane", "Tottenham"),
    ("cristiano ronaldo", "Ronaldo", "Real Madrid"),
    ("lewandowski", "Lewandowski", "Bayern München"),
    ("rodri villarreal", "Rodri", "Villarreal"),
    ("daniel alves", "Dani Alves", "PSG"),
]

PRESENTATION_EXTRA_PLAYERS = [
    ("mbappe", "Mbappé", "PSG"),
    ("modric", "Modrić", "Real Madrid"),
    ("sterling", "Sterling", "Manchester City"),
    ("robben", "Robben", "Bayern München"),
    ("chiesa", "Chiesa", "Fiorentina"),
    ("vertonghen", "Vertonghen", "Tottenham"),
]

TEAM_SHORT_NAMES = {
    "Tottenham Hotspur": "Tottenham",
    "Bayern München": "Bayern München",
}

NULL_VALIDATION_PERMUTATIONS = 200

SHORT_ARCHETYPE_LABELS = {
    "Advanced creative midfielder": "advanced creator",
    "Ball-winning holding midfielder": "holding ball-winner",
    "Ball-winning wide defender": "ball-winning FB",
    "Combative box-to-box midfielder": "box-to-box mid",
    "Conservative long-ball fullback": "long-ball FB",
    "Creative inside forward": "inside forward",
    "Creative shooting forward": "creative forward",
    "Crossing chance-creation fullback": "crossing FB",
    "Defensive possession midfielder": "defensive possession mid",
    "Duel-heavy target striker": "target striker",
    "Duel-heavy wide forward": "duel wide forward",
    "High-pressure shooting forward": "pressing forward",
    "High-volume possession progressor": "possession progressor",
    "Long-ball aerial stopper": "aerial stopper",
    "Possession fullback": "possession FB",
    "Secure possession centre back": "secure CB",
    "Shot-heavy central finisher": "central finisher",
    "Wide crossing midfielder": "wide crossing mid",
}


def ensure_dirs() -> None:
    for path in [PNG_DIR, PDF_DIR, SVG_DIR, PRESENTATION_CLEAN_DIR, TABLES_DIR, MANIFESTS_DIR, DOCS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def clean_text(value: object) -> str:
    text = decode_escaped_unicode(value)
    if any(ord(ch) in {194, 195, 196, 197} for ch in text):
        for encoding in ("latin1", "cp1252"):
            try:
                return text.encode(encoding).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
    if "Ã" in text:
        try:
            return text.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    if "Ã" in text or "Â" in text:
        try:
            return text.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text
    return text


def archive_existing_outputs() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_dir = LOCAL_ARCHIVE_ROOT / timestamp
    archive_dir.mkdir(parents=True, exist_ok=True)

    if OUT_ROOT.exists() and any(OUT_ROOT.iterdir()):
        shutil.move(str(OUT_ROOT), str(archive_dir / "previous_final_wyscout_outfield"))
        ensure_dirs()

    if LEGACY_FINAL_PLOTS.exists():
        legacy_archive = archive_dir / "legacy_final_plots"
        moved = []
        for path in LEGACY_FINAL_PLOTS.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(LEGACY_FINAL_PLOTS)
            if rel.parts and rel.parts[0] == "archive":
                continue
            destination = legacy_archive / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destination))
            moved.append({"source": str(path.relative_to(PROJECT_ROOT)), "archive": str(destination.relative_to(PROJECT_ROOT))})
        for directory in sorted([p for p in LEGACY_FINAL_PLOTS.rglob("*") if p.is_dir()], reverse=True):
            try:
                directory.rmdir()
            except OSError:
                pass
        try:
            LEGACY_FINAL_PLOTS.rmdir()
        except OSError:
            pass
        if moved:
            pd.DataFrame(moved).to_csv(archive_dir / "archived_legacy_final_plots.csv", index=False)

    return archive_dir


def load_players() -> pd.DataFrame:
    df = pd.read_csv(WYSCOUT_PLAYERS)
    for column in ["shortName", "fullName", "team_name"]:
        df[column] = df[column].map(clean_text)
    df = add_player_snapshot_labels(df)
    df["macro_role_group"] = df["macro_role_group"].str.lower()
    return df


def load_team_composition() -> pd.DataFrame:
    df = pd.read_csv(TEAM_COMPOSITION)
    df["team_name"] = df["team_name"].map(clean_text)
    return add_team_snapshot_labels(df)


def stable_rf_r2() -> float:
    metrics = pd.read_csv(STABLE_METRICS)
    return float(metrics.loc[metrics["metric"].eq("stable_rf_logo_r2"), "value"].iloc[0])


def load_json_records(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def lookup_from_json(path: Path, name_columns: tuple[str, ...]) -> dict[int, str]:
    lookup: dict[int, str] = {}
    for row in load_json_records(path):
        raw_id = row.get("wyId") or row.get("id")
        if raw_id is None:
            continue
        name = ""
        for column in name_columns:
            candidate = row.get(column)
            if candidate:
                name = clean_text(candidate)
                break
        if name:
            lookup[int(raw_id)] = name
    return lookup


def event_file_competition(path: Path) -> str:
    name = path.stem.replace("events_", "")
    return competition_display(name)


def event_file_season(path: Path) -> str:
    name = path.stem.replace("events_", "")
    if name in {"World_Cup"}:
        return "2018"
    if name in {"European_Championship"}:
        return "2016"
    return "2017/18"


def build_raw_wyscout_event_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    event_files = sorted(WYSCOUT_EVENTS_DIR.glob("events_*.json")) if WYSCOUT_EVENTS_DIR.exists() else []
    preferred = WYSCOUT_EVENTS_DIR / "events_World_Cup.json"
    sample_file = preferred if preferred.exists() else (event_files[0] if event_files else None)
    sample_events = load_json_records(sample_file) if sample_file else []
    player_lookup = lookup_from_json(WYSCOUT_PLAYERS_JSON, ("shortName", "fullName", "name"))
    team_lookup = lookup_from_json(WYSCOUT_TEAMS_JSON, ("name", "officialName"))

    summary_rows = []
    for path in event_files:
        summary_rows.append(
            {
                "raw_file": path.relative_to(PROJECT_ROOT).as_posix(),
                "competition": event_file_competition(path),
                "season": event_file_season(path),
                "row_unit": "one event/action",
                "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "sampled_for_examples": path == sample_file,
                "exact_event_count_if_sampled": len(sample_events) if path == sample_file else np.nan,
                "typical_columns": "eventId; matchId; teamId; playerId; eventName; subEventName; tags; positions; eventSec; matchPeriod",
            }
        )
    summary = pd.DataFrame(summary_rows)

    def event_minute(event: dict[str, object]) -> float:
        seconds = pd.to_numeric(event.get("eventSec"), errors="coerce")
        if pd.isna(seconds):
            return np.nan
        period = str(event.get("matchPeriod", ""))
        offset = {"2H": 45, "E1": 90, "E2": 105}.get(period, 0)
        return offset + float(seconds) / 60

    candidates = []
    for index, event in enumerate(sample_events):
        minute = event_minute(event)
        if pd.isna(minute) or minute < 4:
            continue
        event_name = clean_text(event.get("eventName", "unknown"))
        sub_event = clean_text(event.get("subEventName", ""))
        candidates.append({"index": index, "event": event, "event_name": event_name, "sub_event": sub_event, "minute": minute})

    targets = [
        ("Pass", 8),
        ("Shot", 18),
        ("Duel", 28),
        ("Free Kick", 38),
        ("Foul", 52),
        ("Others on the ball", 64),
        ("Save attempt", 76),
    ]
    selected: list[dict[str, object]] = []
    used_indices: set[int] = set()
    for event_name, target_minute in targets:
        options = [row for row in candidates if row["event_name"] == event_name and int(row["index"]) not in used_indices]
        if not options:
            continue
        picked = min(options, key=lambda row: abs(float(row["minute"]) - target_minute))
        selected.append(picked)
        used_indices.add(int(picked["index"]))

    if len(selected) < 5:
        used_types = {str(row["event_name"]) for row in selected}
        for row in sorted(candidates, key=lambda item: (str(item["event_name"]) in used_types, abs(float(item["minute"]) - 45))):
            if int(row["index"]) in used_indices:
                continue
            selected.append(row)
            used_indices.add(int(row["index"]))
            used_types.add(str(row["event_name"]))
            if len(selected) >= 6:
                break

    selected = sorted(selected[:7], key=lambda row: float(row["minute"]))
    example_rows = []
    for selected_row in selected:
        event = selected_row["event"]
        event_name = str(selected_row["event_name"])
        sub_event = str(selected_row["sub_event"])
        positions = event.get("positions") or []
        start = positions[0] if positions and isinstance(positions[0], dict) else {}
        tags = event.get("tags") or []
        tag_ids = [str(tag.get("id")) for tag in tags if isinstance(tag, dict) and tag.get("id") is not None]
        minute = int(round(float(selected_row["minute"])))
        player_id = event.get("playerId")
        team_id = event.get("teamId")
        example_rows.append(
            {
                "source_file": sample_file.relative_to(PROJECT_ROOT).as_posix() if sample_file else "",
                "competition": event_file_competition(sample_file) if sample_file else "",
                "season": event_file_season(sample_file) if sample_file else "",
                "match_id": event.get("matchId"),
                "team": team_lookup.get(int(team_id), str(team_id)) if team_id is not None else "",
                "player": player_lookup.get(int(player_id), str(player_id)) if player_id is not None else "",
                "event_type": event_name,
                "subevent_type": sub_event,
                "minute": minute,
                "match_period": event.get("matchPeriod"),
                "start_x_0_100": start.get("x"),
                "start_y_0_100": start.get("y"),
                "tag_ids": ";".join(tag_ids[:6]),
                "raw_row_unit": "one event/action",
            }
        )
    examples = pd.DataFrame(example_rows)
    return summary, examples


def plot_raw_event_example(examples: pd.DataFrame) -> dict[str, object]:
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.axis("off")
    ax.text(0.02, 0.92, "What one raw Wyscout row looks like", ha="left", fontsize=22, fontweight="bold", transform=ax.transAxes)

    if examples.empty:
        ax.text(0.02, 0.55, "No local raw Wyscout event file was available for a tiny example export.", ha="left", fontsize=14, transform=ax.transAxes)
    else:
        table = examples.head(6).copy()
        table["action"] = table["event_type"].astype(str) + np.where(table["subevent_type"].fillna("").astype(str).eq(""), "", " / " + table["subevent_type"].astype(str))
        table["start_xy"] = table.apply(lambda row: f"({row['start_x_0_100']}, {row['start_y_0_100']})", axis=1)
        view = table[["team", "player", "action", "minute", "start_xy"]].fillna("")
        mpl_table = ax.table(cellText=view.to_numpy(), colLabels=["Team", "Player", "Action", "Minute", "Start x/y"], loc="center", cellLoc="left", colLoc="left", bbox=[0.02, 0.15, 0.96, 0.64])
        mpl_table.auto_set_font_size(False)
        mpl_table.set_fontsize(9.2)
        for (row, _col), cell in mpl_table.get_celld().items():
            cell.set_edgecolor("#E2E8F0")
            if row == 0:
                cell.set_text_props(fontweight="bold", color="#111827")
                cell.set_facecolor("#F1F5F9")
            else:
                cell.set_facecolor("white")
    save_figure(fig, "fig_raw_event_data_example")
    return manifest_row("fig_raw_event_data_example", "Raw event data example", "Tiny local example of raw Wyscout event/action rows before aggregation.")


def role_for_label(label: str, players: pd.DataFrame | None = None) -> str:
    details = ARCHETYPE_ROLE_DETAILS.get(label)
    if details:
        return details["role_group"]
    if players is not None:
        subset = players[players["final_manual_label"] == label]
        if not subset.empty:
            return str(subset["macro_role_group"].mode().iloc[0]).lower()
    return "midfielder"


def save_figure(fig: plt.Figure, stem: str, presentation_fig: plt.Figure | None = None) -> list[Path]:
    paths = [
        PNG_DIR / f"{stem}.png",
        PDF_DIR / f"{stem}.pdf",
        SVG_DIR / f"{stem}.svg",
    ]
    fig.tight_layout()
    fig.savefig(paths[0], dpi=320, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    if presentation_fig is None:
        shutil.copy2(paths[0], PRESENTATION_CLEAN_DIR / f"{stem}.png")
    else:
        presentation_fig.tight_layout()
        presentation_fig.savefig(PRESENTATION_CLEAN_DIR / f"{stem}.png", dpi=320, bbox_inches="tight")
        plt.close(presentation_fig)
    plt.close(fig)
    return paths


def manifest_row(stem: str, title: str, description: str, intended_use: str = "main report / presentation", caveat: str = "") -> dict[str, object]:
    return {
        "filename": f"{stem}.png",
        "png_path": (PNG_DIR / f"{stem}.png").relative_to(PROJECT_ROOT).as_posix(),
        "pdf_path": (PDF_DIR / f"{stem}.pdf").relative_to(PROJECT_ROOT).as_posix(),
        "svg_path": (SVG_DIR / f"{stem}.svg").relative_to(PROJECT_ROOT).as_posix(),
        "presentation_path": (PRESENTATION_CLEAN_DIR / f"{stem}.png").relative_to(PROJECT_ROOT).as_posix(),
        "plot_title": title,
        "description": description,
        "intended_use": intended_use,
        "caveat": caveat,
        "source_script": SOURCE_SCRIPT,
    }


def competition_display(value: str) -> str:
    mapping = {
        "England": "Premier League",
        "Spain": "La Liga",
        "Germany": "Bundesliga",
        "Italy": "Serie A",
        "France": "Ligue 1",
        "World_Cup": "World Cup",
        "European_Championship": "Euro",
    }
    return mapping.get(str(value), str(value).replace("_", " "))


def team_short(value: object) -> str:
    text = clean_text(value)
    return TEAM_SHORT_NAMES.get(text, text)


def team_feature_label(feature: str) -> str:
    if feature.startswith("top_") and feature.endswith("_minutes_share"):
        parts = feature.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            return f"Archetype {parts[1]} minutes share"
    source_feature = feature.removeprefix("count_") if feature.startswith("count_") else feature
    label = short_feature_label(source_feature)
    label = (
        label.replace("CB", "centre back")
        .replace("FB", "fullback")
        .replace("FW", "forward")
        .replace("points/match", "points per match")
    )
    if label.endswith(" mid"):
        label = f"{label[:-4]} midfielder"
    label = " ".join(label.split())
    label = label[:1].upper() + label[1:]
    if feature.startswith("minutes_share_"):
        return f"{label} minutes share"
    if feature.startswith("count_"):
        return f"{label} count"
    if feature.startswith("share_"):
        return f"{label} share"
    if feature.endswith("_share"):
        return label
    return label


def team_feature_label_mapping(features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in sorted(set(features)):
        rows.append(
            {
                "feature": feature,
                "clean_label": team_feature_label(feature),
                "label_note": "Clean plotting label; exact feature name retained for reproducibility.",
            }
        )
    return pd.DataFrame(rows)


def select_named(players: pd.DataFrame, targets: list[tuple[str, str, str]]) -> pd.DataFrame:
    work = players.copy()
    work["search"] = (
        work["shortName"].fillna("").map(normalize_name)
        + " "
        + work["fullName"].fillna("").map(normalize_name)
        + " "
        + work["team_name"].fillna("").map(normalize_name)
    )
    rows = []
    for query, display, preferred_team in targets:
        tokens = normalize_name(query).split()
        subset = work[work["search"].map(lambda text: all(token in text for token in tokens))].copy()
        if subset.empty:
            continue
        if preferred_team:
            team_norm = normalize_name(clean_text(preferred_team))
            preferred = subset[subset["team_name"].map(normalize_name).str.contains(team_norm.split()[0], na=False)]
            if not preferred.empty:
                subset = preferred
        subset["minutes_numeric"] = pd.to_numeric(subset["minutes"], errors="coerce").fillna(0)
        row = subset.sort_values("minutes_numeric", ascending=False).iloc[0].copy()
        display_clean = clean_text(display)
        row["display_name"] = display_clean
        row["plot_label"] = f"{display_clean} ({team_short(row['team_name'])}, 2017/18)"
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def model_diagnostics(team_df: pd.DataFrame) -> dict[str, object]:
    domestic = team_df[team_df.get("tournament_mode", False) == False].copy()  # noqa: E712
    feature_columns = select_model_feature_columns(domestic)
    x = domestic[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.to_numeric(domestic["points_per_match"], errors="coerce")
    groups = domestic["competition"].astype(str)
    splits = list(LeaveOneGroupOut().split(x, y, groups=groups))
    models = get_team_success_models()
    rows = []
    predictions = None
    for name, model in models.items():
        if name == "baseline_mean":
            y_pred = np.zeros(len(y), dtype=float)
            for train_idx, test_idx in splits:
                y_pred[test_idx] = float(y.iloc[train_idx].mean())
        else:
            y_pred = cross_val_predict(clone(model), x, y, cv=splits)
        metrics = regression_metrics(y, y_pred)
        rows.append({"model": name, "rows": len(domestic), "features": len(feature_columns), **metrics})
        if name == "random_forest":
            predictions = domestic[["competition", "team_id", "team_name", "team_snapshot_label", "points_per_match"]].copy()
            predictions["actual"] = y.to_numpy()
            predictions["predicted"] = y_pred
            predictions["residual"] = predictions["predicted"] - predictions["actual"]
    rf = clone(models["random_forest"])
    rf.fit(x, y)
    importance = pd.DataFrame({"feature": feature_columns, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
    performance = pd.DataFrame(rows)
    performance.loc[performance["model"].eq("random_forest"), "r2"] = stable_rf_r2()
    return {
        "domestic": domestic,
        "feature_columns": feature_columns,
        "performance": performance,
        "predictions": predictions,
        "importance": importance,
        "x": x,
        "y": y,
        "splits": splits,
    }


def plot_pipeline() -> dict[str, object]:
    steps = [
        ("Wyscout events", "passes, shots,\nduels, tackles"),
        ("Outfield snapshots", "player-team-\nseason rows"),
        ("18 archetypes", "clustered role\nprofiles"),
        ("Team composition", "archetype minutes\nshares"),
        ("Team success", "points per match\nLOGO validation"),
    ]
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.axis("off")
    xs = np.linspace(0.09, 0.91, len(steps))
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["purple"], PALETTE["vermillion"]]
    for idx, ((title, body), x) in enumerate(zip(steps, xs)):
        ax.add_patch(plt.Rectangle((x - 0.078, 0.42), 0.156, 0.25, fc=colors[idx], ec=colors[idx], alpha=0.17, lw=2.2))
        ax.text(x, 0.61, title, ha="center", va="center", fontsize=14, fontweight="bold")
        ax.text(x, 0.50, body, ha="center", va="center", fontsize=11, color="#333333")
        if idx < len(steps) - 1:
            ax.annotate("", xy=(xs[idx + 1] - 0.1, 0.545), xytext=(x + 0.1, 0.545), arrowprops=dict(arrowstyle="->", lw=2, color="#555555"))
    ax.text(0.02, 0.88, "Final Wyscout outfield pipeline", fontsize=22, fontweight="bold", ha="left")
    save_figure(fig, "fig01_data_pipeline")
    return manifest_row("fig01_data_pipeline", "Final Wyscout outfield pipeline", "Events to outfield snapshots to archetypes to team-success association.")


def plot_data_overview(players: pd.DataFrame, team_df: pd.DataFrame) -> dict[str, object]:
    domestic_rows = int((team_df.get("tournament_mode", False) == False).sum())  # noqa: E712
    metrics = pd.DataFrame(
        [
            {"metric": "Outfield player snapshots", "value": len(players), "color": PALETTE["blue"]},
            {"metric": "Frozen outfield archetypes", "value": players["final_manual_label"].nunique(), "color": PALETTE["orange"]},
            {"metric": "Team-composition rows", "value": len(team_df), "color": PALETTE["green"]},
            {"metric": "Domestic model rows", "value": domestic_rows, "color": PALETTE["purple"]},
            {"metric": "Competitions", "value": players["competition"].nunique(), "color": PALETTE["grey"]},
        ]
    )
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    bars = ax.barh(metrics["metric"], metrics["value"], color=metrics["color"], edgecolor="white")
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    add_title(ax, "Wyscout outfield data overview")
    for bar, value in zip(bars, metrics["value"]):
        ax.text(bar.get_width() + metrics["value"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{int(value):,}", va="center", fontweight="bold")
    ax.set_xlim(0, metrics["value"].max() * 1.18)
    save_figure(fig, "fig02_wyscout_data_overview")
    return manifest_row("fig02_wyscout_data_overview", "Wyscout outfield data overview", "Counts for the main outfield Wyscout dataset and team model rows.")


def plot_competition_coverage(players: pd.DataFrame) -> dict[str, object]:
    counts = players["competition"].value_counts().rename_axis("competition").reset_index(name="snapshots")
    counts["competition_label"] = counts["competition"].map(competition_display)
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    colors = [PALETTE["blue"] if comp not in {"World Cup", "Euro"} else PALETTE["grey"] for comp in counts["competition_label"]]
    bars = ax.barh(counts["competition_label"], counts["snapshots"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Outfield player snapshots")
    add_title(ax, "Competition coverage")
    for bar, value in zip(bars, counts["snapshots"]):
        ax.text(bar.get_width() + 6, bar.get_y() + bar.get_height() / 2, f"{int(value):,}", va="center", fontweight="bold")
    save_figure(fig, "fig03_competition_coverage")
    return manifest_row("fig03_competition_coverage", "Competition coverage", "Outfield player snapshot counts by Wyscout competition.")


def plot_role_distribution(players: pd.DataFrame) -> dict[str, object]:
    counts = players["macro_role_group"].value_counts().reindex(ROLE_ORDER).fillna(0).reset_index()
    counts.columns = ["role_group", "snapshots"]
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    bars = ax.bar(counts["role_group"].str.title(), counts["snapshots"], color=[ROLE_COLORS[r] for r in counts["role_group"]], edgecolor="white")
    ax.set_ylabel("Outfield player snapshots")
    add_title(ax, "Role-group distribution")
    for bar, value in zip(bars, counts["snapshots"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 18, f"{int(value):,}", ha="center", fontweight="bold")
    ax.set_ylim(0, counts["snapshots"].max() * 1.18)
    save_figure(fig, "fig04_role_group_distribution")
    return manifest_row("fig04_role_group_distribution", "Role-group distribution", "Snapshot counts by broad outfield role group.")


def scatter_map(players: pd.DataFrame, highlights: pd.DataFrame, stem: str, title: str, label_col: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    for role in ROLE_ORDER:
        group = players[players["macro_role_group"].eq(role)]
        ax.scatter(group["pca_1"], group["pca_2"], s=32, alpha=0.62, color=ROLE_COLORS[role], label=role.title(), edgecolor="none")
    if not highlights.empty:
        ax.scatter(highlights["pca_1"], highlights["pca_2"], s=112, color="#111111", edgecolor="white", linewidth=1.4, zorder=6)
        repel_annotations(ax, highlights, "pca_1", "pca_2", label_col, fontsize=9)
    ax.set_xlabel("PCA dimension 1")
    ax.set_ylabel("PCA dimension 2")
    add_title(ax, title)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    return fig


def plot_named_player_map(players: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    report_named = select_named(players, REPORT_NAMED_PLAYERS)
    presentation_named = select_named(players, REPORT_NAMED_PLAYERS + PRESENTATION_EXTRA_PLAYERS)
    report_fig = scatter_map(
        players,
        report_named,
        "fig05_named_player_archetype_map",
        "Named player snapshots on the archetype map",
        "plot_label",
    )
    presentation_fig = scatter_map(
        players,
        presentation_named,
        "fig05_named_player_archetype_map",
        "Named player snapshots",
        "plot_label",
    )
    save_figure(report_fig, "fig05_named_player_archetype_map", presentation_fig=presentation_fig)
    named = presentation_named.copy()
    return (
        manifest_row(
            "fig05_named_player_archetype_map",
            "Named player archetype map",
            "Report version has fewer labels; presentation version has more named snapshots.",
            caveat="Snapshot labels are examples, not career identities.",
        ),
        named,
    )


def plot_archetype_centres(players: pd.DataFrame) -> dict[str, object]:
    centres = players.groupby("final_manual_label")[["pca_1", "pca_2"]].mean().reset_index()
    centres["role_group"] = centres["final_manual_label"].map(lambda label: role_for_label(label, players))
    centres["short_label"] = centres["final_manual_label"].map(lambda label: SHORT_ARCHETYPE_LABELS.get(label, label))
    role_rank = {role: idx for idx, role in enumerate(ROLE_ORDER)}
    centres["role_rank"] = centres["role_group"].map(role_rank).fillna(99)
    centres = centres.sort_values(["role_rank", "short_label"]).reset_index(drop=True)
    centres["centre_number"] = np.arange(1, len(centres) + 1)
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    for role in ROLE_ORDER:
        group = players[players["macro_role_group"].eq(role)]
        ax.scatter(group["pca_1"], group["pca_2"], s=28, alpha=0.66, color=ROLE_COLORS[role], edgecolor="none", label=role.title())
    ax.scatter(centres["pca_1"], centres["pca_2"], s=220, color=[ROLE_COLORS[r] for r in centres["role_group"]], edgecolor="white", linewidth=1.8, zorder=5)
    for row in centres.itertuples(index=False):
        ax.text(row.pca_1, row.pca_2, str(row.centre_number), ha="center", va="center", fontsize=9, fontweight="bold", color="white", zorder=6)
    ax.set_xlabel("PCA dimension 1")
    ax.set_ylabel("PCA dimension 2")
    ax.legend(loc="upper right", frameon=True)
    add_title(ax, "Archetype centres")
    save_figure(fig, "fig06_archetype_centres_map")
    centre_table = centres[["centre_number", "short_label", "final_manual_label", "role_group"]].copy()
    write_table(centre_table, "archetype_centre_label_table.csv")
    return manifest_row("fig06_archetype_centres_map", "Archetype centres map", "PCA map of the 18 frozen outfield archetype centres.")


def heatmap_data(players: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    features = [feature for feature in features if feature in players.columns]
    summary = players.groupby("final_manual_label")[features].mean(numeric_only=True)
    z = (summary - summary.mean()) / summary.std(ddof=0).replace(0, np.nan)
    z = z.fillna(0.0)
    order = []
    for role in ROLE_ORDER:
        labels = sorted([label for label in z.index if role_for_label(label, players) == role])
        order.extend(labels)
    return z.loc[order]


def plot_heatmap(players: pd.DataFrame, stem: str, simplified: bool = False) -> dict[str, object]:
    if simplified:
        features = SIMPLIFIED_FEATURES
        title = "Simplified archetype feature matrix"
    else:
        features = [feature for family in FEATURE_FAMILIES.values() for feature in family]
        title = "Archetype feature matrix"
    z = heatmap_data(players, features)
    fig = plt.figure(figsize=(15.0, 9.4 if not simplified else 8.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.045, 0.955], wspace=0.045)
    strip_ax = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1])
    strip = np.array([[to_rgba(ROLE_COLORS[role_for_label(label, players)])] for label in z.index])
    strip_ax.imshow(strip, aspect="auto")
    strip_ax.set_xticks([])
    strip_ax.set_yticks([])
    image = ax.imshow(z.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-2.1, vmax=2.1)
    ax.set_yticks(np.arange(len(z.index)))
    ax.set_yticklabels([wrap_text(label, 24) for label in z.index], fontsize=9)
    ax.set_xticks(np.arange(len(z.columns)))
    ax.set_xticklabels([short_feature_label(feature) for feature in z.columns], rotation=35, ha="right", fontsize=9)
    if not simplified:
        cursor = 0
        for family, family_features in FEATURE_FAMILIES.items():
            available = [feature for feature in family_features if feature in z.columns]
            if not available:
                continue
            if cursor:
                ax.axvline(cursor - 0.5, color="white", lw=2.2)
            cursor += len(available)
    for role in ROLE_ORDER[1:]:
        first = next((idx for idx, label in enumerate(z.index) if role_for_label(label, players) == role), None)
        if first is not None:
            ax.axhline(first - 0.5, color="white", lw=2.2)
            strip_ax.axhline(first - 0.5, color="white", lw=2.2)
    cbar = fig.colorbar(image, ax=ax, fraction=0.022, pad=0.025)
    cbar.set_label("Feature z-score")
    add_title(ax, title)
    save_figure(fig, stem)
    return manifest_row(stem, title, "Role-indicated outfield archetype feature heatmap.", caveat="Feature values are standardized across archetypes.")


def plot_model_performance(diagnostics: dict[str, object]) -> tuple[dict[str, object], pd.DataFrame]:
    perf = diagnostics["performance"].copy()
    label_map = {
        "baseline_mean": "Mean baseline",
        "ridge": "Ridge",
        "elasticnet": "Elastic Net",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
    }
    perf["model_label"] = perf["model"].map(label_map)
    order = ["baseline_mean", "ridge", "elasticnet", "random_forest", "gradient_boosting"]
    perf["order"] = perf["model"].map({model: idx for idx, model in enumerate(order)})
    view = perf.sort_values("order")
    fig, axes = plt.subplots(1, 2, figsize=SLIDE_SIZE)
    colors = [PALETTE["grey"] if model == "baseline_mean" else PALETTE["blue"] for model in view["model"]]
    axes[0].barh(view["model_label"], view["mae"], color=colors)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("MAE")
    axes[0].set_title("MAE", loc="left", fontweight="bold", pad=10)
    axes[0].set_xlim(0, view["mae"].max() * 1.15)
    for y, value in enumerate(view["mae"]):
        axes[0].text(value + view["mae"].max() * 0.025, y, f"{value:.2f}", va="center", fontweight="bold")
    axes[1].barh(view["model_label"], view["r2"], color=colors)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="#333333", lw=1)
    axes[1].set_xlabel("R²")
    axes[1].set_title("R²", loc="left", fontweight="bold", pad=10)
    axes[1].set_xlim(min(-0.1, view["r2"].min() - 0.08), max(0.62, view["r2"].max() + 0.12))
    for y, value in enumerate(view["r2"]):
        offset = 0.018 if value >= 0 else -0.018
        axes[1].text(value + offset, y, f"{value:.2f}", va="center", ha="left" if value >= 0 else "right", fontweight="bold")
    fig.suptitle("Team-success model performance", x=0.02, y=0.99, ha="left", fontsize=21, fontweight="bold")
    save_figure(fig, "fig08_model_performance")
    return manifest_row("fig08_model_performance", "Model performance", "LOGO model comparison against a mean baseline.", caveat="Associative validation only."), perf


def plot_predicted_actual(diagnostics: dict[str, object]) -> tuple[dict[str, object], pd.DataFrame]:
    pred = diagnostics["predictions"].copy()
    label_rows = pred.reindex(pred["residual"].abs().sort_values(ascending=False).head(5).index).copy()
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.scatter(pred["actual"], pred["predicted"], s=72, color=PALETTE["blue"], alpha=0.88, edgecolor="white", linewidth=0.9)
    lower = min(pred["actual"].min(), pred["predicted"].min()) - 0.08
    upper = max(pred["actual"].max(), pred["predicted"].max()) + 0.08
    ax.plot([lower, upper], [lower, upper], color="#333333", ls="--", lw=1.2, label="Perfect prediction")
    label_rows["plot_label"] = label_rows["team_snapshot_label"]
    repel_annotations(ax, label_rows, "actual", "predicted", "plot_label", fontsize=8)
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("Actual points per match")
    ax.set_ylabel("Predicted points per match")
    ax.legend(loc="upper left")
    add_title(ax, "Predicted vs actual team success")
    save_figure(fig, "fig09_predicted_vs_actual_team_success")
    return manifest_row("fig09_predicted_vs_actual_team_success", "Predicted vs actual team success", "Random Forest LOGO predictions with largest residual labels.", caveat="Residual labels are diagnostic."), pred


def top_bottom_differences(team_df: pd.DataFrame) -> pd.DataFrame:
    domestic = team_df[team_df.get("tournament_mode", False) == False].copy()  # noqa: E712
    high = domestic[domestic["points_per_match"] >= domestic["points_per_match"].quantile(0.75)]
    low = domestic[domestic["points_per_match"] <= domestic["points_per_match"].quantile(0.25)]
    rows = []
    for column in [col for col in domestic.columns if col.startswith("minutes_share_")]:
        rows.append(
            {
                "feature": column,
                "high_ppm_mean": high[column].mean(),
                "low_ppm_mean": low[column].mean(),
                "difference_high_minus_low": high[column].mean() - low[column].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("difference_high_minus_low", ascending=False)


def plot_top_bottom(team_df: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    diffs = top_bottom_differences(team_df)
    view = pd.concat([diffs.head(6), diffs.tail(6)]).sort_values("difference_high_minus_low")
    colors = [PALETTE["orange"] if value > 0 else PALETTE["blue"] for value in view["difference_high_minus_low"]]
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    y_pos = np.arange(len(view))
    ax.barh(y_pos, view["difference_high_minus_low"], color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([team_feature_label(value) for value in view["feature"]])
    ax.axvline(0, color="#333333", lw=1)
    ax.set_xlabel("Difference in archetype minutes share")
    add_title(ax, "Top vs bottom team archetype differences")
    span = max(abs(view["difference_high_minus_low"].min()), abs(view["difference_high_minus_low"].max()))
    ax.set_xlim(-span * 1.22, span * 1.22)
    for y, value in zip(y_pos, view["difference_high_minus_low"]):
        ax.text(value + (span * 0.04 if value >= 0 else -span * 0.04), y, f"{value:+.2f}", va="center", ha="left" if value >= 0 else "right", fontweight="bold")
    save_figure(fig, "fig10_top_bottom_archetype_differences")
    return manifest_row("fig10_top_bottom_archetype_differences", "Top vs bottom archetype differences", "Descriptive archetype share differences between stronger and weaker team snapshots.", caveat="Descriptive only."), diffs


def plot_feature_importance(diagnostics: dict[str, object]) -> tuple[dict[str, object], pd.DataFrame]:
    importance = diagnostics["importance"].copy()
    view = importance.head(10).sort_values("importance", ascending=False)
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    y_pos = np.arange(len(view))
    ax.barh(y_pos, view["importance"], color=PALETTE["green"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([team_feature_label(feature) for feature in view["feature"]])
    ax.invert_yaxis()
    ax.set_xlabel("Random Forest feature importance")
    add_title(ax, "Team-composition feature importance")
    ax.set_xlim(0, view["importance"].max() * 1.16)
    for y, value in zip(y_pos, view["importance"]):
        ax.text(value + view["importance"].max() * 0.025, y, f"{value:.3f}", va="center", fontweight="bold")
    save_figure(fig, "fig11_team_composition_feature_importance")
    return manifest_row("fig11_team_composition_feature_importance", "Team-composition feature importance", "Top Random Forest composition features.", caveat="Model sensitivity only."), importance


def plot_squad_balance(team_df: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    domestic = team_df[team_df.get("tournament_mode", False) == False].copy()  # noqa: E712
    top = domestic[domestic["points_per_match"] >= domestic["points_per_match"].quantile(0.75)]
    rows = []
    for role in ROLE_ORDER:
        rows.append({"role_group": role, "profile": "Top teams", "minutes_share": top[f"{role}_minutes_share"].mean()})
    reference = {"attacker": 0.30, "midfielder": 0.30, "defender": 0.40}
    for role, share in reference.items():
        rows.append({"role_group": role, "profile": "Simple reference", "minutes_share": share})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    x = np.arange(len(ROLE_ORDER))
    width = 0.34
    for idx, profile in enumerate(table["profile"].unique()):
        subset = table[table["profile"] == profile].set_index("role_group").loc[ROLE_ORDER]
        ax.bar(x + (idx - 0.5) * width, subset["minutes_share"], width=width, label=profile, color=[ROLE_COLORS[r] for r in ROLE_ORDER], alpha=0.95 if idx == 0 else 0.62, edgecolor="white", hatch="" if idx == 0 else "//")
    ax.set_xticks(x)
    ax.set_xticklabels([role.title() for role in ROLE_ORDER])
    ax.set_ylabel("Outfield minutes share")
    ax.set_ylim(0, 0.55)
    ax.legend(loc="upper right")
    add_title(ax, "Squad-template balance")
    save_figure(fig, "fig12_squad_template_balance")
    return manifest_row("fig12_squad_template_balance", "Squad-template balance", "Outfield-only role balance diagnostic.", caveat="Diagnostic only."), table


def formation_scores() -> pd.DataFrame:
    target = {"centre_back": 2, "fullback": 2, "holding_midfielder": 1, "progressor_midfielder": 1, "creator_midfielder": 1, "wide_forward": 2, "striker": 1}
    rows = []
    for formation, slots in FORMATION_SLOTS.items():
        matched = sum(min(slots.count(slot), need) for slot, need in target.items())
        required = sum(target.values())
        rows.append({"formation": formation, "role_slot_fit_score": round(matched / required, 3), "matched_reference_slots": matched, "required_reference_slots": required})
    return pd.DataFrame(rows).sort_values(["role_slot_fit_score", "formation"], ascending=[False, True])


def plot_formation_fit() -> tuple[dict[str, object], pd.DataFrame]:
    scores = formation_scores()
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    colors = [PALETTE["orange"] if form in {"4-3-3", "4-2-3-1"} else PALETTE["blue"] for form in scores["formation"]]
    ax.barh(scores["formation"], scores["role_slot_fit_score"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Role-slot fit score")
    ax.set_xlim(0, 1.08)
    add_title(ax, "Formation role-slot fit")
    for y, row in enumerate(scores.itertuples(index=False)):
        note = " tied best" if row.formation in {"4-3-3", "4-2-3-1"} else ""
        ax.text(row.role_slot_fit_score + 0.015, y, f"{row.role_slot_fit_score:.2f}{note}", va="center")
    save_figure(fig, "fig13_formation_role_slot_fit")
    return manifest_row("fig13_formation_role_slot_fit", "Formation role-slot fit", "Optional role-slot fit diagnostic.", intended_use="optional support", caveat="Diagnostic only."), scores


def permutation_null_validation(diagnostics: dict[str, object], n_permutations: int = NULL_VALIDATION_PERMUTATIONS) -> pd.DataFrame:
    x = diagnostics["x"]
    y = diagnostics["y"]
    splits = diagnostics["splits"]
    base_model = clone(get_team_success_models()["random_forest"])
    if hasattr(base_model, "n_estimators"):
        base_model.set_params(n_estimators=120)
    rng = np.random.default_rng(42)
    rows = []
    for idx in range(n_permutations):
        permuted = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
        y_pred = cross_val_predict(clone(base_model), x, permuted, cv=splits)
        metrics = regression_metrics(permuted, y_pred)
        rows.append({"permutation": idx + 1, "null_r2": metrics["r2"], "null_mae": metrics["mae"], "null_rmse": metrics["rmse"]})
    return pd.DataFrame(rows)


def plot_null_model_validation(diagnostics: dict[str, object]) -> tuple[dict[str, object], pd.DataFrame]:
    null_df = permutation_null_validation(diagnostics)
    real_r2 = stable_rf_r2()
    percentile = float((null_df["null_r2"] <= real_r2).mean() * 100)
    p_value = float((1 + (null_df["null_r2"] >= real_r2).sum()) / (len(null_df) + 1))
    null_df["real_rf_logo_r2"] = real_r2
    null_df["real_r2_percentile_vs_null"] = percentile
    null_df["permutation_p_value"] = p_value
    null_df["n_permutations"] = len(null_df)
    write_table(null_df, "final_null_model_validation.csv")

    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.hist(null_df["null_r2"], bins=12, color="#CBD5E1", edgecolor="white")
    ax.axvline(real_r2, color=PALETTE["orange"], lw=3)
    y_top = ax.get_ylim()[1]
    ax.text(real_r2, y_top * 0.88, f"Real R² = {real_r2:.2f}\nPercentile = {percentile:.0f}%\np ≈ {p_value:.3f}", ha="left", va="top", fontsize=11, fontweight="bold", color="#111827")
    ax.set_xlabel("LOGO R²")
    ax.set_ylabel("Permuted-target runs")
    for text in list(ax.texts):
        text.remove()
    ax.text(
        real_r2 + 0.006,
        y_top * 0.88,
        f"Real R2 = {real_r2:.2f}\nNull percentile = {percentile:.0f}%\nPermutation p ~= {p_value:.3f}\nPermutations = {len(null_df)}",
        ha="left",
        va="top",
        fontsize=11,
        fontweight="bold",
        color="#111827",
    )
    ax.set_xlabel("LOGO R2")
    add_title(ax, "Model performance versus random target")
    save_figure(fig, "fig14_null_model_validation")
    return (
        manifest_row(
            "fig14_null_model_validation",
            "Model performance versus random target",
            "Random Forest LOGO R² compared with a lightweight permuted-target null distribution.",
            intended_use="recommended validation",
            caveat=f"Permutation check uses {len(null_df)} target shuffles.",
        ),
        null_df,
    )


def plot_residual_diagnostics(diagnostics: dict[str, object]) -> dict[str, object]:
    pred = diagnostics["predictions"].copy()
    label_rows = pred.reindex(pred["residual"].abs().sort_values(ascending=False).head(5).index).copy()
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.scatter(pred["actual"], pred["residual"], s=72, color=PALETTE["blue"], alpha=0.88, edgecolor="white", linewidth=0.9)
    ax.axhline(0, color="#333333", lw=1.2, ls="--")
    label_rows["plot_label"] = label_rows["team_snapshot_label"]
    repel_annotations(ax, label_rows, "actual", "residual", "plot_label", fontsize=8)
    ax.set_xlabel("Actual points per match")
    ax.set_ylabel("Prediction residual (predicted minus actual)")
    y_span = max(abs(pred["residual"].min()), abs(pred["residual"].max()))
    ax.set_ylim(-y_span * 1.22, y_span * 1.22)
    add_title(ax, "Residual diagnostics")
    save_figure(fig, "fig15_residual_diagnostics")
    return manifest_row("fig15_residual_diagnostics", "Residual diagnostics", "Random Forest LOGO residuals against actual points per match.", intended_use="recommended validation")


def plot_top_quartile_roc(diagnostics: dict[str, object]) -> dict[str, object] | None:
    pred = diagnostics["predictions"].copy()
    threshold = float(pred["actual"].quantile(0.75))
    y_true = (pred["actual"] >= threshold).astype(int)
    if y_true.nunique() < 2:
        write_table(
            pd.DataFrame([{"status": "skipped", "reason": "Top-quarter conversion produced only one class."}]),
            "final_top_quartile_classification_metrics.csv",
        )
        return None
    auc = float(roc_auc_score(y_true, pred["predicted"]))
    fpr, tpr, _thresholds = roc_curve(y_true, pred["predicted"])
    metrics = pd.DataFrame(
        [
            {
                "task": "top_quartile_team_season_auxiliary",
                "score_source": "Random Forest regression predictions",
                "positive_definition": f"actual points_per_match >= {threshold:.3f}",
                "rows": len(pred),
                "positive_rows": int(y_true.sum()),
                "negative_rows": int((1 - y_true).sum()),
                "roc_auc": auc,
                "note": "Auxiliary only; main task remains regression.",
            }
        ]
    )
    write_table(metrics, "final_top_quartile_classification_metrics.csv")

    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.plot(fpr, tpr, color=PALETTE["blue"], lw=3)
    ax.plot([0, 1], [0, 1], color=PALETTE["grey"], lw=1.5, ls="--")
    ax.text(0.58, 0.16, f"AUC = {auc:.2f}", fontsize=14, fontweight="bold", transform=ax.transAxes)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    add_title(ax, "Auxiliary top-team classification check")
    save_figure(fig, "fig16_top_quartile_roc_curve")
    return manifest_row(
        "fig16_top_quartile_roc_curve",
        "Auxiliary top-team classification check",
        "Auxiliary ROC curve from converting points per match into a top-quarter label.",
        intended_use="optional auxiliary validation",
        caveat="Main task remains regression.",
    )


def choices_and_challenges_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "choice_or_challenge": "Use Wyscout as the main data source",
                "decision": "Keep Wyscout as the validated main method.",
                "reason": "It starts from open event data and supports consistent outfield feature engineering.",
                "where_handled": "Final method docs and final Wyscout outfield outputs.",
            },
            {
                "choice_or_challenge": "Aggregate raw events before modelling",
                "decision": "Use player-team-season/player-team-competition snapshots.",
                "reason": "The modelling unit is a player context, not a single action row.",
                "where_handled": "Raw event example, data pipeline, data inventory table.",
            },
            {
                "choice_or_challenge": "Freeze 18 outfield archetypes",
                "decision": "Do not change the final labels.",
                "reason": "The report needs a stable, interpretable role taxonomy.",
                "where_handled": "Archetype centre map, feature matrix, archetype summary table.",
            },
            {
                "choice_or_challenge": "Exclude goalkeepers from the main story",
                "decision": "Remove goalkeeper plots and docs from final visible outputs.",
                "reason": "Public Wyscout data lacks enough shot-stopping and goalkeeper-context detail.",
                "where_handled": "Final docs explain the exclusion.",
            },
            {
                "choice_or_challenge": "Exclude xT/action-value from the main story",
                "decision": "Keep action-value work out of final visible outputs.",
                "reason": "It is a useful appendix idea, but it distracts from the core archetype pipeline.",
                "where_handled": "Final choices and limitations docs.",
            },
            {
                "choice_or_challenge": "Exclude StatsBomb validation from the main story",
                "decision": "Do not include StatsBomb figures in final visible outputs.",
                "reason": "It is external validation, while the final claim is deliberately Wyscout-only.",
                "where_handled": "Final choices and limitations docs.",
            },
            {
                "choice_or_challenge": "Exclude Superliga/Sportmonks from the main story",
                "decision": "Keep it as a separate extension/case study.",
                "reason": "Diagnostics showed strong provider/domain shift, so direct pooling would be weak.",
                "where_handled": "Final choices and limitations docs.",
            },
            {
                "choice_or_challenge": "Interpret team-success model carefully",
                "decision": "Frame results as associations.",
                "reason": "Team composition features can explain patterns, but they do not prove transfer or coaching causality.",
                "where_handled": "Claims and limitations, report/presentation wording.",
            },
            {
                "choice_or_challenge": "Formation fit",
                "decision": "Optional support only.",
                "reason": "It is a role-slot diagnostic, not a tactical or coaching model.",
                "where_handled": "Optional fig13 and final plot selection.",
            },
        ]
    )


def presentation_selection_table(manifest: pd.DataFrame) -> pd.DataFrame:
    order = [
        ("fig01_data_pipeline.png", "Main 1", "Start with the main workflow."),
        ("fig_raw_event_data_example.png", "Main 2", "Show that Wyscout begins as action/event rows."),
        ("fig02_wyscout_data_overview.png", "Main 3", "Explain the scale of the final outfield data."),
        ("fig05_named_player_archetype_map.png", "Main 4", "Use familiar names to make the PCA map intuitive."),
        ("fig07b_archetype_feature_matrix_simplified.png", "Main 5", "Use the simplified matrix for readable role profiles."),
        ("fig08_model_performance.png", "Main 6", "Show that the model beats a mean baseline."),
        ("fig09_predicted_vs_actual_team_success.png", "Main 7", "Show team-season prediction diagnostics."),
        ("fig14_null_model_validation.png", "Main 8", "Show the regression model against a permuted-target null check."),
        ("fig10_top_bottom_archetype_differences.png", "Main 9", "Show composition differences between stronger and weaker teams."),
        ("fig11_team_composition_feature_importance.png", "Main 10", "Show which composition features the model uses."),
        ("fig06_archetype_centres_map.png", "Optional", "Use numbered centres plus the centre-label table if the audience needs all archetypes."),
        ("fig12_squad_template_balance.png", "Optional", "Translate findings into a simple squad-balance view."),
        ("fig13_formation_role_slot_fit.png", "Optional", "Use only if there is time for the role-slot diagnostic."),
        ("fig15_residual_diagnostics.png", "Optional validation", "Show where the regression model over- and under-predicts."),
        ("fig16_top_quartile_roc_curve.png", "Optional auxiliary", "Auxiliary only after converting the regression task to top-quarter classification."),
    ]
    lookup = manifest.set_index("filename").to_dict(orient="index")
    rows = []
    for filename, slide, reason in order:
        meta = lookup.get(filename, {})
        rows.append(
            {
                "filename": filename,
                "suggested_slide": slide,
                "presentation_path": meta.get("presentation_path", ""),
                "plot_title": meta.get("plot_title", filename.replace(".png", "")),
                "why_use_it": reason,
            }
        )
    return pd.DataFrame(rows)


def write_tables(
    players: pd.DataFrame,
    team_df: pd.DataFrame,
    named: pd.DataFrame,
    raw_summary: pd.DataFrame,
    raw_examples: pd.DataFrame,
    perf: pd.DataFrame,
    predictions: pd.DataFrame,
    diffs: pd.DataFrame,
    importance: pd.DataFrame,
    squad_balance: pd.DataFrame,
    manifest: pd.DataFrame,
) -> list[Path]:
    paths = []
    inventory = pd.DataFrame(
        [
            {"item": "Outfield Wyscout player snapshots", "value": len(players), "note": "Main clustering unit"},
            {"item": "Frozen outfield archetypes", "value": players["final_manual_label"].nunique(), "note": "Main role taxonomy"},
            {"item": "Team-composition rows", "value": len(team_df), "note": "All team-competition rows"},
            {"item": "Domestic team-success rows", "value": int((team_df.get("tournament_mode", False) == False).sum()), "note": "LOGO validation rows"},
            {"item": "Stable RF LOGO R2", "value": stable_rf_r2(), "note": "Accepted stable metric"},
        ]
    )
    paths.append(write_table(inventory, "final_data_inventory_summary.csv"))
    paths.append(write_table(raw_summary, "raw_wyscout_data_summary.csv"))
    paths.append(write_table(raw_examples, "raw_wyscout_event_examples.csv"))

    feature_cols = [feature for features in FEATURE_FAMILIES.values() for feature in features if feature in players.columns]
    rows = []
    global_mean = players[feature_cols].mean(numeric_only=True)
    global_std = players[feature_cols].std(ddof=0).replace(0, np.nan)
    for label, group in players.groupby("final_manual_label"):
        z = ((group[feature_cols].mean(numeric_only=True) - global_mean) / global_std).sort_values(ascending=False)
        rows.append(
            {
                "archetype": label,
                "role_group": role_for_label(label, players),
                "snapshots": len(group),
                "median_minutes": round(pd.to_numeric(group["minutes"], errors="coerce").median(), 1),
                "top_features": "; ".join(short_feature_label(feature) for feature in z.head(3).index),
            }
        )
    paths.append(write_table(pd.DataFrame(rows).sort_values(["role_group", "archetype"]), "final_archetype_summary.csv"))

    named_cols = ["display_name", "plot_label", "final_manual_label", "macro_role_group", "minutes"]
    paths.append(write_table(named[named_cols] if not named.empty else pd.DataFrame(columns=named_cols), "final_named_player_examples.csv"))

    perf_out = perf[["model", "rows", "features", "mae", "rmse", "r2"]].copy()
    perf_out["note"] = np.where(perf_out["model"].eq("random_forest"), "stable accepted RF LOGO R2 shown", "")
    paths.append(write_table(perf_out, "final_model_performance_summary.csv"))

    label_map = {
        "baseline_mean": "Mean baseline",
        "ridge": "Ridge",
        "elasticnet": "ElasticNet",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
    }
    metrics = perf.copy()
    metrics["model"] = metrics["model"].map(label_map).fillna(metrics["model"])
    metrics["validation_scheme"] = "LOGO / Leave-One-Competition-Out"
    metrics = metrics.rename(columns={"mae": "MAE", "rmse": "RMSE", "r2": "R2"})
    paths.append(write_table(metrics[["model", "MAE", "RMSE", "R2", "validation_scheme"]], "final_model_validation_metrics.csv"))

    summary = pd.DataFrame(
        [
            {"item": "Largest positive top-vs-bottom archetype differences", "value": "; ".join(team_feature_label(v) for v in diffs.head(3)["feature"]), "interpretation": "More common in top-quarter team snapshots."},
            {"item": "Largest model composition features", "value": "; ".join(team_feature_label(v) for v in importance.head(3)["feature"]), "interpretation": "Most used by the Random Forest model."},
            {"item": "Largest prediction residuals", "value": "; ".join(predictions.reindex(predictions["residual"].abs().sort_values(ascending=False).head(3).index)["team_snapshot_label"]), "interpretation": "Diagnostic outliers only."},
        ]
    )
    paths.append(write_table(summary, "final_team_success_summary.csv"))
    feature_labels = team_feature_label_mapping(list(diffs["feature"]) + list(importance["feature"]))
    paths.append(write_table(feature_labels, "final_feature_label_mapping.csv"))
    paths.append(write_table(manifest[["filename", "plot_title", "intended_use", "description", "caveat"]], "final_plot_selection.csv"))
    paths.append(write_table(presentation_selection_table(manifest), "final_presentation_plot_selection.csv"))
    paths.append(write_table(choices_and_challenges_table(), "final_choices_and_challenges.csv"))
    return paths


def write_table(df: pd.DataFrame, filename: str) -> Path:
    path = TABLES_DIR / filename
    df.to_csv(path, index=False)
    return path


def table_manifest_rows() -> list[dict[str, object]]:
    rows = []
    for path in sorted(TABLES_DIR.glob("*.csv")):
        rows.append(
            {
                "filename": path.name,
                "png_path": "",
                "pdf_path": "",
                "svg_path": "",
                "presentation_path": "",
                "plot_title": "",
                "description": f"Final table: {path.stem.replace('_', ' ')}.",
                "intended_use": "table",
                "caveat": "",
                "source_script": SOURCE_SCRIPT,
            }
        )
    return rows


def write_docs(archive_dir: Path) -> None:
    method = """# Final Outfield Wyscout Method

The final visible project is outfield-Wyscout-only.

Wyscout is event data: raw rows are football actions such as passes, shots, duels, tackles, interceptions, clearances, and crosses. The model does not cluster individual raw actions. Events are aggregated into outfield player-team-season/competition snapshots.

Those outfield snapshots are clustered into 18 frozen archetypes. Teams are represented by archetype minutes shares, and team success is evaluated with Leave-One-Competition-Out validation against points per match.

The main prediction task is regression, so MAE, RMSE, and R2 are the main validation metrics. The null/permutation check compares the real Random Forest LOGO R2 with random target structure. ROC/AUC is only auxiliary because it requires converting points per match into a top-quarter classification label.

Results are associations, not causal transfer advice.

Goalkeepers are excluded from the final main story because the public data does not provide the shot-stopping and cross-claiming detail needed for a proper goalkeeper model. xT/action-value is excluded to keep the main method focused. Superliga/Sportmonks is excluded from the main story because domain-shift diagnostics showed it should not be merged with Wyscout training rows.
"""
    (DOCS_DIR / "FINAL_OUTFIELD_WYSCOUT_METHOD.md").write_text(method, encoding="utf-8")

    plots = """# Final Outfield Wyscout Plots

Use `outputs/final_wyscout_outfield/` as the final main plot folder.

## Main Figures

1. `fig01_data_pipeline`
2. `fig_raw_event_data_example`
3. `fig02_wyscout_data_overview`
4. `fig03_competition_coverage`
5. `fig04_role_group_distribution`
6. `fig05_named_player_archetype_map`
7. `fig06_archetype_centres_map`
8. `fig07_archetype_feature_matrix`
9. `fig07b_archetype_feature_matrix_simplified`
10. `fig08_model_performance`
11. `fig09_predicted_vs_actual_team_success`
12. `fig10_top_bottom_archetype_differences`
13. `fig11_team_composition_feature_importance`
14. `fig12_squad_template_balance`

Optional support: `fig13_formation_role_slot_fit`.

Recommended validation support:

- `fig14_null_model_validation`
- `fig15_residual_diagnostics`

Auxiliary only:

- `fig16_top_quartile_roc_curve`, if included, because ROC requires converting the regression target to top-quarter classification.

Do not use goalkeeper, xT/action-value, StatsBomb, Superliga, source-classifier, or combined-data figures in the main story.
"""
    (DOCS_DIR / "FINAL_OUTFIELD_WYSCOUT_PLOTS.md").write_text(plots, encoding="utf-8")

    presentation = """# What To Use For Presentation

Use `outputs/final_wyscout_outfield/presentation_clean/`.

Recommended main sequence:

1. `fig01_data_pipeline`
2. `fig_raw_event_data_example`
3. `fig02_wyscout_data_overview`
4. `fig05_named_player_archetype_map`
5. `fig07b_archetype_feature_matrix_simplified`
6. `fig08_model_performance`
7. `fig09_predicted_vs_actual_team_success`
8. `fig14_null_model_validation`
9. `fig10_top_bottom_archetype_differences`
10. `fig11_team_composition_feature_importance`

Optional support:

- `fig06_archetype_centres_map`
- `fig12_squad_template_balance`
- `fig13_formation_role_slot_fit`
- `fig15_residual_diagnostics`
- `fig16_top_quartile_roc_curve`

`fig16_top_quartile_roc_curve` is auxiliary only: the main task is regression, and ROC is valid only after converting points per match into top-quarter versus non-top-quarter team seasons.

Avoid goalkeeper, xT/action-value, StatsBomb, Superliga, domain-shift, source-classifier, and combined-data plots in the main talk.
"""
    (DOCS_DIR / "WHAT_TO_USE_FOR_PRESENTATION.md").write_text(presentation, encoding="utf-8")

    report = """# What To Use For Report

Use `outputs/final_wyscout_outfield/png/` and `outputs/final_wyscout_outfield/pdf/`.

Manifest: `outputs/final_wyscout_outfield/manifests/final_wyscout_outfield_manifest.csv`.

Primary report figures:

- `fig01_data_pipeline`
- `fig_raw_event_data_example`
- `fig02_wyscout_data_overview`
- `fig03_competition_coverage`
- `fig04_role_group_distribution`
- `fig05_named_player_archetype_map`
- `fig06_archetype_centres_map`
- `fig07_archetype_feature_matrix`
- `fig08_model_performance`
- `fig09_predicted_vs_actual_team_success`
- `fig10_top_bottom_archetype_differences`
- `fig11_team_composition_feature_importance`
- `fig12_squad_template_balance`
- `fig14_null_model_validation`
- `fig15_residual_diagnostics`

Use `fig07b_archetype_feature_matrix_simplified` in the presentation rather than the full report matrix. Use `fig16_top_quartile_roc_curve` only as an auxiliary appendix check because ROC requires converting the regression target into a top-quarter label.
"""
    (DOCS_DIR / "WHAT_TO_USE_FOR_REPORT.md").write_text(report, encoding="utf-8")

    choices = """# Final Choices And Challenges

The final visible project is intentionally narrow: Wyscout outfield event-derived archetypes and team-composition modelling.

Key decisions:

- Goalkeepers are excluded from the main story because the public data lacks proper shot-stopping context.
- xT/action-value is excluded to keep the method focused.
- StatsBomb validation is excluded from the main visible story because it is external validation, not the training source.
- Superliga/Sportmonks is excluded from the main visible story because provider/domain shift made direct merging scientifically weak.
- Raw Wyscout events are aggregated before modelling because the player snapshot is the meaningful ML unit.
- Team-success results are associations and diagnostics, not causal transfer advice.

The matching table is `outputs/final_wyscout_outfield/tables/final_choices_and_challenges.csv`.
"""
    (DOCS_DIR / "FINAL_CHOICES_AND_CHALLENGES.md").write_text(choices, encoding="utf-8")

    navigation = """# Project Navigation

Default final folder: `outputs/final_wyscout_outfield/`.

Use:

- `outputs/final_wyscout_outfield/png/` for report PNGs.
- `outputs/final_wyscout_outfield/pdf/` for report PDFs.
- `outputs/final_wyscout_outfield/presentation_clean/` for slide-ready PNGs.
- `outputs/final_wyscout_outfield/tables/` for short final tables.
- `outputs/final_wyscout_outfield/manifests/` for the final manifest.

The main story is Wyscout outfield only: raw events -> player snapshots -> 18 frozen archetypes -> team composition -> team-success model.

Raw, external, and processed data are local and ignored. `local_archive/` is also local-only.
"""
    (DOCS_DIR / "PROJECT_NAVIGATION.md").write_text(navigation, encoding="utf-8")

    limitations = """# Claims And Limitations

The final model uses Wyscout event data aggregated into outfield player snapshots. The 18 archetypes are descriptive role profiles, not permanent player identities.

The team-success model evaluates associations between archetype composition and points per match using Leave-One-Competition-Out validation. It does not prove causality, transfer value, or tactical superiority.

Because the main task is regression, MAE, RMSE, and R2 are the primary validation metrics. ROC/AUC is only an auxiliary diagnostic after converting the target to a top-quarter label. The null/permutation validation is useful as a sanity check against random target structure, not as a new modelling claim.

Goalkeepers, xT/action-value, StatsBomb validation, Superliga/Sportmonks, and combined-data diagnostics are excluded from the final visible story to keep the main claim focused and defensible.
"""
    (DOCS_DIR / "CLAIMS_AND_LIMITATIONS.md").write_text(limitations, encoding="utf-8")

    _ = archive_dir


def write_readme() -> None:
    readme = OUT_ROOT / "README.md"
    readme.write_text(
        """# Final Wyscout Outfield Outputs

This is the main final output folder for the project.

It contains only the outfield-Wyscout story:

Wyscout events -> outfield player snapshots -> 18 outfield archetypes -> team composition -> team-success model.

Subfolders:

- `png/`: report-ready PNG figures.
- `pdf/`: report PDF figures.
- `svg/`: vector exports.
- `presentation_clean/`: slide-ready PNG figures.
- `tables/`: short final summary tables.
- `manifests/`: final plot manifest.

Excluded from this main folder: goalkeepers, xT/action-value, StatsBomb, Superliga/Sportmonks, source-classifier, and combined-data diagnostics.
""",
        encoding="utf-8",
    )


def build_final_outfield_outputs() -> dict[str, object]:
    archive_dir = archive_existing_outputs()
    ensure_dirs()
    set_project_plot_style()
    players = load_players()
    team_df = load_team_composition()
    diagnostics = model_diagnostics(team_df)
    raw_summary, raw_examples = build_raw_wyscout_event_tables()

    manifest_rows = [
        plot_pipeline(),
        plot_raw_event_example(raw_examples),
        plot_data_overview(players, team_df),
        plot_competition_coverage(players),
        plot_role_distribution(players),
    ]
    named_row, named = plot_named_player_map(players)
    manifest_rows.append(named_row)
    manifest_rows.extend(
        [
            plot_archetype_centres(players),
            plot_heatmap(players, "fig07_archetype_feature_matrix", simplified=False),
            plot_heatmap(players, "fig07b_archetype_feature_matrix_simplified", simplified=True),
        ]
    )
    perf_row, perf = plot_model_performance(diagnostics)
    pred_row, predictions = plot_predicted_actual(diagnostics)
    diff_row, diffs = plot_top_bottom(team_df)
    imp_row, importance = plot_feature_importance(diagnostics)
    squad_row, squad_balance = plot_squad_balance(team_df)
    formation_row, formation = plot_formation_fit()
    null_row, null_validation = plot_null_model_validation(diagnostics)
    residual_row = plot_residual_diagnostics(diagnostics)
    roc_row = plot_top_quartile_roc(diagnostics)
    manifest_rows.extend([perf_row, pred_row, diff_row, imp_row, squad_row, formation_row, null_row, residual_row])
    if roc_row is not None:
        manifest_rows.append(roc_row)

    manifest = pd.DataFrame(manifest_rows)
    table_paths = write_tables(players, team_df, named, raw_summary, raw_examples, perf, predictions, diffs, importance, squad_balance, manifest)
    final_manifest = pd.concat([manifest, pd.DataFrame(table_manifest_rows())], ignore_index=True)
    final_manifest.to_csv(MANIFEST_PATH, index=False)
    write_docs(archive_dir)
    write_readme()
    return {
        "archive_dir": archive_dir.relative_to(PROJECT_ROOT).as_posix(),
        "plots": len(manifest),
        "tables": len(list(TABLES_DIR.glob("*.csv"))),
        "folder": OUT_ROOT.relative_to(PROJECT_ROOT).as_posix(),
    }
