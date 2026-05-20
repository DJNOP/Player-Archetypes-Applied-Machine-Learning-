import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.final_plot_cleanup import (  # noqa: E402
    MAIN_CLEAN_FIGURES_DIR,
    PRESENTATION_CLEAN_FIGURES_DIR,
    add_note,
    append_to_manifest,
    manifest_rows,
    prepare_clean_plot_dirs,
    save_clean_figure,
    set_clean_style,
)


MODEL_PATH = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "squad_template_model_informed.csv"
BALANCED_CANDIDATES = [
    PROJECT_ROOT / "outputs" / "latest" / "tables" / "squad_template_balanced_with_gk.csv",
    PROJECT_ROOT / "outputs" / "archive" / "20260515_212451" / "tables" / "squad_template_balanced.csv",
]
META_PATH = PROJECT_ROOT / "outputs" / "deliverables" / "main_report" / "figures_clean" / "fig08_squad_template_outfield_balance_metadata.csv"


def load_balanced() -> pd.DataFrame:
    for path in BALANCED_CANDIDATES:
        if path.exists():
            return pd.read_csv(path)
    return pd.read_csv(MODEL_PATH)


def plot_outfield(pivot: pd.DataFrame, output_dir: Path, stem: str, presentation: bool = False) -> list[Path]:
    fig, ax = plt.subplots(figsize=(7.2 if presentation else 6.8, 4.7))
    pivot.plot.bar(ax=ax, color=["#4c78a8", "#f28e2b"])
    ax.set_ylim(0, max(0.5, float(pivot.max().max()) * 1.25))
    ax.set_ylabel("Target minutes share")
    ax.set_xlabel("Outfield role group")
    ax.set_title("Squad template outfield balance", loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="", frameon=False)
    add_note(fig, "Outfield-only plot: goalkeeper tick removed because GK shares are handled separately.")
    return save_clean_figure(fig, output_dir, stem)


def main() -> None:
    prepare_clean_plot_dirs()
    set_clean_style()
    model = pd.read_csv(MODEL_PATH)
    balanced = load_balanced()
    outfield_roles = ["defender", "midfielder", "attacker"]
    frames = []
    for label, df in [("Model-informed", model), ("Balanced", balanced)]:
        subset = df[df["role_group"].isin(outfield_roles)].copy()
        frames.append(subset.groupby("role_group", as_index=False)["target_minutes_share"].sum().assign(template=label))
    role = pd.concat(frames, ignore_index=True)
    pivot = role.pivot(index="role_group", columns="template", values="target_minutes_share").reindex(outfield_roles).fillna(0)
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    role.to_csv(META_PATH, index=False)
    main_paths = plot_outfield(pivot, MAIN_CLEAN_FIGURES_DIR, "fig08_squad_template_outfield_balance_clean", presentation=False)
    slide_paths = plot_outfield(pivot, PRESENTATION_CLEAN_FIGURES_DIR, "slide_squad_template_balance", presentation=True)
    append_to_manifest(
        manifest_rows(
            main_paths + [META_PATH],
            MODEL_PATH,
            "main_report_clean",
            "Replace old fig08 in final report",
            "Outfield-only squad template role-balance plot with no empty goalkeeper category.",
            "Goalkeeper slot is not plotted here; GK extension is covered separately.",
        )
        + manifest_rows(
            slide_paths,
            MODEL_PATH,
            "presentation_clean",
            "Use in presentation",
            "Presentation version of outfield squad-template balance.",
            "Goalkeeper slot is not plotted here; GK extension is covered separately.",
        )
    )
    print("Saved clean squad template plots; goalkeeper category removed from outfield chart.")


if __name__ == "__main__":
    main()
