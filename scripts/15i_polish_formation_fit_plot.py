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


SOURCE = PROJECT_ROOT / "outputs" / "final_report" / "tables" / "formation_fit_scores_available_data.csv"
META_PATH = PROJECT_ROOT / "outputs" / "deliverables" / "main_report" / "figures_clean" / "fig09_formation_fit_scores_clean_metadata.csv"


def plot_formation(data: pd.DataFrame, output_dir: Path, stem: str, presentation: bool = False) -> list[Path]:
    plot = data.sort_values("fit_score")
    best_score = plot["fit_score"].max()
    colors = ["#59a14f" if abs(value - best_score) < 1e-9 else "#4c78a8" for value in plot["fit_score"]]
    fig, ax = plt.subplots(figsize=(7.4 if presentation else 7.0, 4.8))
    y_pos = list(range(len(plot)))
    ax.barh(y_pos, plot["fit_score"], color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot["formation"])
    for y, (_, row) in enumerate(plot.iterrows()):
        label = f"{row['fit_score']:.2f}"
        if abs(row["fit_score"] - best_score) < 1e-9:
            label += "  best"
        ax.text(row["fit_score"] + 0.015, y, label, va="center", fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Role-slot fit score")
    ax.set_ylabel("Formation")
    ax.set_title("Formation role-slot fit", loc="left", fontweight="bold")
    add_note(fig, "Diagnostic only: checks role-slot balance, not tactics, coaching style, or causal formation effects.")
    return save_clean_figure(fig, output_dir, stem)


def main() -> None:
    prepare_clean_plot_dirs()
    set_clean_style()
    data = pd.read_csv(SOURCE)
    if "squad" in data.columns:
        data = data[data["squad"].astype(str).str.contains("available_data_starting_xi", case=False, na=False)].copy()
    data["diagnostic_label"] = "Role-slot diagnostic only; not a tactical/coach model"
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(META_PATH, index=False)
    main_paths = plot_formation(data, MAIN_CLEAN_FIGURES_DIR, "fig09_formation_fit_scores_clean", presentation=False)
    slide_paths = plot_formation(data, PRESENTATION_CLEAN_FIGURES_DIR, "slide_formation_fit_scores", presentation=True)
    append_to_manifest(
        manifest_rows(
            main_paths + [META_PATH],
            SOURCE,
            "main_report_clean",
            "Replace old fig09 in final report",
            "Formation role-slot fit plot with diagnostic-only labelling.",
            "This is not a tactical or coach model.",
        )
        + manifest_rows(
            slide_paths,
            SOURCE,
            "presentation_clean",
            "Use in presentation",
            "Presentation version of role-slot formation fit.",
            "This is not a tactical or coach model.",
        )
    )
    print("Saved polished formation fit plots.")


if __name__ == "__main__":
    main()
