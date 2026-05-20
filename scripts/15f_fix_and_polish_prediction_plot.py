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
    decode_escaped_unicode,
    manifest_rows,
    prepare_clean_plot_dirs,
    save_clean_figure,
    set_clean_style,
)


SOURCE = PROJECT_ROOT / "outputs" / "archive" / "20260515_212451" / "tables" / "team_success_prediction_residuals.csv"
META = PROJECT_ROOT / "outputs" / "deliverables" / "main_report" / "figures_clean" / "fig06_prediction_plot_clean_metadata.csv"


def plot_prediction(data: pd.DataFrame, output_dir: Path, stem: str, presentation: bool = False) -> list[Path]:
    fig, ax = plt.subplots(figsize=(7.0 if presentation else 6.4, 5.4))
    ax.scatter(data["actual"], data["predicted"], alpha=0.72, s=40 if presentation else 30, color="#4c78a8", edgecolor="white", linewidth=0.4)
    low = min(data["actual"].min(), data["predicted"].min()) - 0.05
    high = max(data["actual"].max(), data["predicted"].max()) + 0.05
    ax.plot([low, high], [low, high], "--", color="#333333", lw=1)
    label_count = 6 if presentation else 8
    for _, row in data.sort_values("abs_error", ascending=False).head(label_count).iterrows():
        ax.annotate(
            row["team_name_clean"],
            (row["actual"], row["predicted"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8 if presentation else 7,
            color="#222222",
        )
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Actual points per match")
    ax.set_ylabel("Predicted points per match")
    title = "Predicted vs actual team success"
    subtitle = "Leave-One-Competition-Out validation, predicted points per match"
    ax.set_title(f"{title}\n{subtitle}", loc="left", fontweight="bold")
    add_note(fig, "Largest residuals labelled. Association model only; not causal proof.")
    return save_clean_figure(fig, output_dir, stem)


def main() -> None:
    prepare_clean_plot_dirs()
    set_clean_style()
    data = pd.read_csv(SOURCE)
    data = data[
        data["target"].eq("points_per_match")
        & data["validation"].eq("leave_one_competition_out")
        & data["model"].eq("random_forest")
    ].copy()
    data["team_name_clean"] = data["team_name"].map(decode_escaped_unicode)
    data["unicode_fixed"] = data["team_name"].ne(data["team_name_clean"])
    META.parent.mkdir(parents=True, exist_ok=True)
    data[["team_name", "team_name_clean", "unicode_fixed", "actual", "predicted", "abs_error"]].to_csv(META, index=False)

    main_paths = plot_prediction(data, MAIN_CLEAN_FIGURES_DIR, "fig06_predicted_vs_actual_team_success_clean", presentation=False)
    slide_paths = plot_prediction(data, PRESENTATION_CLEAN_FIGURES_DIR, "slide_predicted_vs_actual_team_success", presentation=True)
    append_to_manifest(
        manifest_rows(
            main_paths,
            SOURCE,
            "main_report_clean",
            "Replace old fig06 in final report",
            "Clean predicted-vs-actual plot with decoded team names and LOGO context.",
            "Largest residuals are diagnostics; the model is associative, not causal.",
        )
        + manifest_rows(
            slide_paths,
            SOURCE,
            "presentation_clean",
            "Use in presentation",
            "Presentation version of predicted-vs-actual team success.",
            "Largest residuals are diagnostics; the model is associative, not causal.",
        )
        + manifest_rows(
            [META],
            SOURCE,
            "main_report_clean",
            "Audit metadata",
            "Metadata confirming escaped Unicode team names were decoded.",
            "Use only for plot QA.",
        )
    )
    print(f"Saved clean prediction plots. Unicode fixes: {int(data['unicode_fixed'].sum())}")


if __name__ == "__main__":
    main()
