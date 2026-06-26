"""
Create thesis-ready figures from the final resit outputs.

"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SCRIPT_VERSION = "MAIN_THESIS_FIGURES_BRFSS_12ITER_6IN_WORD_NATIVE_v4"


# =========================
# LABELS
# =========================
MODEL_LABELS = {
    "LogisticRegression_baseline": "Logistic regression",
    "RandomForest": "Random forest",
    "XGBoost": "XGBoost",
}

VARIABLE_LABELS = {
    "HYPERTENSION": "Blood-pressure status",
    "ALCOHOL_FREQ": "Alcohol frequency",
    "BMI_CAT": "BMI category",
    "CHOLESTEROL": "Cholesterol status",
    "INCOME": "Income",
    "PHYS_ACTIVITY": "Physical activity",
    "EDUCATION": "Education",
    "AGE": "Age",
    "SEX": "Sex",
    "SMOKING": "Smoking status",
}

SUBGROUP_LABELS = {
    "SEX": "Sex",
    "AGE_GROUP": "Age",
    "EDUCATION_GROUP": "Education",
    "INCOME_GROUP": "Income",
}

COMBINED_SUBGROUPS = {
    "AGE_EDUCATION_GROUP",
    "SEX_INCOME_GROUP",
}


# =========================
# STYLE
# =========================
COLORS = {
    "brfss_blue": "#2E3192",
    "brfss_green": "#009A44",
    "red": "#C0392B",
    "gray": "#777777",
    "light_gray": "#E8E8E8",
    "text": "#2F2F2F",
}

MODEL_COLORS = {
    "LogisticRegression_baseline": COLORS["brfss_blue"],
    "RandomForest": COLORS["red"],
    "XGBoost": COLORS["brfss_green"],
}

# Line styles make Figure 2 readable even in grayscale.
MODEL_LINESTYLES = {
    "LogisticRegression_baseline": "-",
    "RandomForest": "--",
    "XGBoost": "-.",
}

# Native 6-inch figures for Word insertion at width = 6".
FIGSIZE_PR_READABLE = (6.0, 4.0)
FIGSIZE_FEATURE = (6.0, 3.8)
FIGSIZE_SUBGROUP_COMPACT = (6.0, 3.8)
FIGSIZE_COMBINED_COMPACT = (6.0, 4.4)
FIGSIZE_CALIBRATION = (6.0, 4.0)

DPI = 300

# Same x-axis scale for Figure 4 and Figure 5.
# 80 gives enough room for labels while reducing empty space.
ERROR_RATE_XLIM = 80


def set_thesis_style() -> None:
    """Set global matplotlib styling for polished thesis figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.linewidth": 0.8,
            "axes.edgecolor": COLORS["text"],
            "axes.labelcolor": COLORS["text"],
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "text.color": COLORS["text"],
        }
    )


def apply_common_axis_style(ax: plt.Axes) -> None:
    """Apply consistent thesis styling to horizontal bar charts."""
    ax.set_facecolor("white")
    ax.set_axisbelow(True)

    ax.grid(axis="x", linestyle="-", linewidth=0.5, alpha=0.16)
    ax.grid(axis="y", visible=False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["text"])
    ax.spines["bottom"].set_color(COLORS["text"])

    ax.tick_params(axis="x", labelsize=9, length=3)
    ax.tick_params(axis="y", labelsize=9, length=3)

    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)


def apply_common_line_style(ax: plt.Axes) -> None:
    """Apply consistent thesis styling for line plots."""
    ax.set_facecolor("white")
    ax.set_axisbelow(True)

    ax.grid(True, linestyle="-", linewidth=0.5, alpha=0.16)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["text"])
    ax.spines["bottom"].set_color(COLORS["text"])

    ax.tick_params(axis="x", labelsize=9, length=3)
    ax.tick_params(axis="y", labelsize=9, length=3)

    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)


def apply_pr_axis_style(ax: plt.Axes) -> None:
    """Readable but visually consistent styling for the precision-recall curve."""
    apply_common_line_style(ax)

    ax.tick_params(axis="x", labelsize=10, length=3.5, width=0.9)
    ax.tick_params(axis="y", labelsize=10, length=3.5, width=0.9)

    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)

    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.grid(True, linestyle="-", linewidth=0.45, alpha=0.16)


# =========================
# HELPERS
# =========================
def maybe_extract_zip(zip_path: Path, output_dir: Path) -> Path:
    """Extract a resit_outputs zip if output_dir does not already exist."""
    if output_dir.exists():
        return output_dir

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Could not find output directory '{output_dir}' or zip file '{zip_path}'."
        )

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(output_dir.parent)

    if not output_dir.exists():
        raise FileNotFoundError(
            f"Extracted '{zip_path}', but did not find expected folder '{output_dir}'."
        )

    return output_dir


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return path


def clean_existing_figures(thesis_fig_dir: Path) -> None:
    """Remove old generated figures so outdated versions cannot remain."""
    thesis_fig_dir.mkdir(parents=True, exist_ok=True)

    base_names = [
        "figure_2_pr_curves_thesis",
        "figure_3_feature_importance_thesis",
        "figure_4_subgroup_error_rates_thesis",
        "figure_5_combined_subgroup_error_rates_thesis",
        "appendix_calibration_curves_thesis",
    ]

    suffixes = [".png", ".svg", ".pdf"]

    for base_name in base_names:
        for suffix in suffixes:
            path = thesis_fig_dir / f"{base_name}{suffix}"
            if path.exists():
                path.unlink()
                print(f"Removed old figure: {path}")


def save_figure(fig: plt.Figure, path: Path) -> None:
    """
    Save a figure in PNG plus vector formats.

    PNG is kept for compatibility. SVG/PDF are useful for sharper Word/PDF export.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout(pad=0.5)

    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)

    plt.close(fig)

    print(f"Saved: {path}")
    print(f"Saved: {path.with_suffix('.svg')}")
    print(f"Saved: {path.with_suffix('.pdf')}")


def get_test_prevalence(test_results: pd.DataFrame) -> float:
    """Calculate positive-class prevalence from one test-results row."""
    row = test_results.iloc[0]
    total = row["tn"] + row["fp"] + row["fn"] + row["tp"]
    positives = row["fn"] + row["tp"]
    return float(positives / total)


def validate_rate_columns(df: pd.DataFrame, path: Path) -> None:
    required_columns = {"subgroup", "group", "fnr", "fpr"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns in {path}: {missing_columns}")


def add_rate_percentages(df: pd.DataFrame) -> pd.DataFrame:
    """Convert FNR/FPR to percentages if stored as proportions."""
    df = df.copy()
    df["fnr_pct"] = df["fnr"] * 100 if df["fnr"].max() <= 1 else df["fnr"]
    df["fpr_pct"] = df["fpr"] * 100 if df["fpr"].max() <= 1 else df["fpr"]
    return df


def add_bar_labels(
    ax: plt.Axes,
    bars,
    fmt: str = "{:.1f}",
    suffix: str = "",
    x_offset: float = 0.5,
    fontsize: float = 7.0,
) -> None:
    """Add subtle value labels to horizontal bars."""
    for bar in bars:
        width = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2

        ax.text(
            width + x_offset,
            y,
            fmt.format(width) + suffix,
            va="center",
            ha="left",
            fontsize=fontsize,
            color="#4A4A4A",
            clip_on=False,
        )


def add_group_separators(ax: plt.Axes, positions: list[float]) -> None:
    """Add subtle horizontal separators between subgroup blocks."""
    for pos in positions:
        ax.axhline(
            pos,
            color=COLORS["light_gray"],
            linewidth=0.8,
            zorder=0,
        )


def add_compact_legend(ax: plt.Axes, loc: str = "lower right") -> None:
    """Apply a compact legend style."""
    ax.legend(
        loc=loc,
        frameon=True,
        framealpha=0.92,
        edgecolor="#D0D0D0",
        facecolor="white",
        fontsize=8.2,
        borderpad=0.42,
        labelspacing=0.28,
        handlelength=1.6,
    )


def find_combined_subgroup_file(output_dir: Path) -> Path:
    """
    Find the CSV containing combined subgroup metrics.

    The script tries common filenames first, then scans the subgroups folder for
    a CSV that contains AGE_EDUCATION_GROUP or SEX_INCOME_GROUP.
    """
    subgroups_dir = output_dir / "subgroups"

    candidate_paths = [
        subgroups_dir / "combined_subgroup_metrics_with_distribution_resit.csv",
        subgroups_dir / "combined_subgroup_metrics_resit.csv",
        subgroups_dir / "all_subgroup_metrics_with_distribution_resit.csv",
        subgroups_dir / "subgroup_metrics_best_model_resit.csv",
        subgroups_dir / "individual_subgroup_metrics_with_distribution_resit.csv",
    ]

    for path in candidate_paths:
        if path.exists():
            try:
                df = pd.read_csv(path)
                if {"subgroup", "group", "fnr", "fpr"}.issubset(df.columns):
                    if df["subgroup"].isin(COMBINED_SUBGROUPS).any():
                        return path
            except Exception:
                pass

    if subgroups_dir.exists():
        for path in subgroups_dir.glob("*.csv"):
            try:
                df = pd.read_csv(path)
                if {"subgroup", "group", "fnr", "fpr"}.issubset(df.columns):
                    if df["subgroup"].isin(COMBINED_SUBGROUPS).any():
                        return path
            except Exception:
                continue

    raise FileNotFoundError(
        "Could not find a combined subgroup metrics CSV containing "
        "AGE_EDUCATION_GROUP or SEX_INCOME_GROUP with fnr/fpr columns."
    )


def find_calibration_file(output_dir: Path) -> Path | None:
    """Find calibration-curve data if available. Return None if not found."""
    models_dir = output_dir / "models"

    candidate_paths = [
        models_dir / "calibration_curve_data_resit.csv",
        models_dir / "calibration_curves_resit.csv",
        models_dir / "calibration_data_resit.csv",
    ]

    for path in candidate_paths:
        if path.exists():
            return path

    if models_dir.exists():
        for path in models_dir.glob("*calibration*.csv"):
            return path

    return None


def identify_calibration_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    """
    Identify model, mean predicted probability, and observed fraction columns
    in calibration data using common naming patterns.
    """
    columns = set(df.columns)

    model_candidates = ["model", "model_name", "Model"]
    pred_candidates = [
        "mean_predicted_probability",
        "mean_predicted_prob",
        "mean_predicted_value",
        "mean_pred",
        "pred_mean",
        "prob_pred",
    ]
    frac_candidates = [
        "fraction_of_positives",
        "frac_pos",
        "observed_fraction",
        "observed_rate",
        "prob_true",
    ]

    model_col = next((c for c in model_candidates if c in columns), None)
    pred_col = next((c for c in pred_candidates if c in columns), None)
    frac_col = next((c for c in frac_candidates if c in columns), None)

    if model_col is None or pred_col is None or frac_col is None:
        raise ValueError(
            "Could not identify calibration columns. "
            f"Available columns: {list(df.columns)}"
        )

    return model_col, pred_col, frac_col


# =========================
# FIGURE 2
# Precision-recall curves
# =========================
def make_pr_curve_figure(output_dir: Path, thesis_fig_dir: Path) -> None:
    pr_path = require_file(output_dir / "models" / "pr_curve_data_resit.csv")
    test_path = require_file(output_dir / "models" / "test_results_resit.csv")

    pr_df = pd.read_csv(pr_path)
    test_df = pd.read_csv(test_path)

    tuned_df = test_df[
        test_df["threshold_label"].astype(str).str.lower() == "tuned"
    ].copy()

    prevalence = get_test_prevalence(test_df)

    fig, ax = plt.subplots(figsize=FIGSIZE_PR_READABLE)

    for model_name, group in pr_df.groupby("model", sort=False):
        group = group.sort_values("recall")

        if len(group) > 4000:
            idx = np.linspace(0, len(group) - 1, 4000).astype(int)
            group = group.iloc[np.unique(idx)]

        label = MODEL_LABELS.get(model_name, model_name)

        pr_auc_values = tuned_df.loc[tuned_df["model"] == model_name, "pr_auc"]
        if not pr_auc_values.empty:
            label = f"{label} (PR-AUC = {pr_auc_values.iloc[0]:.3f})"

        ax.plot(
            group["recall"],
            group["precision"],
            linewidth=2.2,
            color=MODEL_COLORS.get(model_name, None),
            linestyle=MODEL_LINESTYLES.get(model_name, "-"),
            label=label,
        )

    ax.axhline(
        prevalence,
        linestyle=(0, (4, 3)),
        linewidth=1.8,
        color=COLORS["gray"],
        alpha=0.9,
        label=f"No-skill baseline ({prevalence:.3f})",
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    apply_pr_axis_style(ax)

    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        edgecolor="#D0D0D0",
        facecolor="white",
        fontsize=8.4,
        borderpad=0.45,
        labelspacing=0.28,
        handlelength=1.9,
    )

    save_figure(fig, thesis_fig_dir / "figure_2_pr_curves_thesis.png")


# =========================
# FIGURE 3
# Grouped XGBoost feature importance
# =========================
def make_feature_importance_figure(output_dir: Path, thesis_fig_dir: Path) -> None:
    path = require_file(
        output_dir / "models" / "feature_importance_grouped_best_model_resit.csv"
    )

    df = pd.read_csv(path)
    df = df.sort_values("importance", ascending=True).copy()
    df["label"] = df["original_variable"].map(VARIABLE_LABELS).fillna(
        df["original_variable"]
    )

    fig, ax = plt.subplots(figsize=FIGSIZE_FEATURE)

    bars = ax.barh(
        df["label"],
        df["importance"],
        color=COLORS["brfss_blue"],
        height=0.68,
    )

    ax.set_xlabel("Relative gain-based importance")
    ax.set_ylabel("")

    max_value = float(df["importance"].max())
    ax.set_xlim(0, max_value * 1.10)

    add_bar_labels(
        ax,
        bars,
        fmt="{:.3f}",
        suffix="",
        x_offset=max_value * 0.012,
        fontsize=7.8,
    )

    apply_common_axis_style(ax)

    save_figure(fig, thesis_fig_dir / "figure_3_feature_importance_thesis.png")


# =========================
# FIGURE 4
# Main subgroup error rates
# =========================
def make_subgroup_error_rates_figure(output_dir: Path, thesis_fig_dir: Path) -> None:
    path = require_file(
        output_dir / "subgroups" / "individual_subgroup_metrics_with_distribution_resit.csv"
    )

    df = pd.read_csv(path)
    validate_rate_columns(df, path)

    df = df[df["subgroup"].isin(SUBGROUP_LABELS)].copy()

    def make_display_group(row: pd.Series) -> str | None:
        subgroup = str(row["subgroup"])
        group = str(row["group"])

        if subgroup == "SEX":
            if group in {"Female", "2", "2.0"}:
                return "Female"
            if group in {"Male", "1", "1.0"}:
                return "Male"

        if subgroup == "AGE_GROUP":
            if group in {"Young", "Young (<50)", "Younger", "Younger (<50)"}:
                return "Young (<50)"
            if group in {"Old", "Old (>=50)", "Older", "Older (≥50)", "Old (≥50)"}:
                return "Old (≥50)"

        if subgroup == "EDUCATION_GROUP":
            if group == "Low education":
                return "Low education"
            if group == "High education":
                return "High education"

        if subgroup == "INCOME_GROUP":
            if group == "Low income":
                return "Low income"
            if group == "High income":
                return "High income"

        return None

    df["display_group"] = df.apply(make_display_group, axis=1)
    df = df.dropna(subset=["display_group"]).copy()
    df = add_rate_percentages(df)

    order = [
        "Female",
        "Male",
        "Young (<50)",
        "Old (≥50)",
        "Low education",
        "High education",
        "Low income",
        "High income",
    ]

    df["display_group"] = pd.Categorical(
        df["display_group"],
        categories=order,
        ordered=True,
    )
    df = df.sort_values("display_group")

    if df["display_group"].isna().any() or len(df) != len(order):
        found = df["display_group"].astype(str).tolist()
        raise ValueError(
            "Main subgroup figure did not find exactly the expected eight groups. "
            f"Found: {found}"
        )

    y = np.arange(len(df))
    height = 0.30

    fig, ax = plt.subplots(figsize=FIGSIZE_SUBGROUP_COMPACT)

    fnr_bars = ax.barh(
        y - height / 2,
        df["fnr_pct"],
        height=height,
        label="False negative rate",
        color=COLORS["brfss_blue"],
    )

    fpr_bars = ax.barh(
        y + height / 2,
        df["fpr_pct"],
        height=height,
        label="False positive rate",
        color=COLORS["brfss_green"],
    )

    ax.set_yticks(y)
    ax.set_yticklabels(df["display_group"], fontsize=9)
    ax.invert_yaxis()

    ax.set_xlabel("Rate (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, ERROR_RATE_XLIM)

    add_group_separators(ax, [1.5, 3.5, 5.5])
    apply_common_axis_style(ax)

    # Percentages are intentionally kept for quick interpretability in the thesis.
    add_bar_labels(ax, fnr_bars, fmt="{:.1f}", suffix="%", x_offset=0.5, fontsize=7.4)
    add_bar_labels(ax, fpr_bars, fmt="{:.1f}", suffix="%", x_offset=0.5, fontsize=7.4)

    add_compact_legend(ax, loc="lower right")

    save_figure(fig, thesis_fig_dir / "figure_4_subgroup_error_rates_thesis.png")


# =========================
# FIGURE 5
# Combined subgroup error rates
# =========================
def make_combined_subgroup_error_rates_figure(
    output_dir: Path,
    thesis_fig_dir: Path,
) -> None:
    path = find_combined_subgroup_file(output_dir)

    df = pd.read_csv(path)
    validate_rate_columns(df, path)

    df = df[df["subgroup"].isin(COMBINED_SUBGROUPS)].copy()

    def normalize_text(value: object) -> str:
        return str(value).strip()

    def make_display_group(row: pd.Series) -> str | None:
        subgroup = normalize_text(row["subgroup"])
        group = normalize_text(row["group"])
        group_lower = group.lower()

        if subgroup == "AGE_EDUCATION_GROUP":
            if "young" in group_lower:
                age_label = "<50"
            elif "old" in group_lower or "older" in group_lower:
                age_label = "≥50"
            else:
                return None

            if "high education" in group_lower:
                edu_label = "high education"
            elif "low education" in group_lower:
                edu_label = "low education"
            else:
                return None

            return f"{age_label}, {edu_label}"

        if subgroup == "SEX_INCOME_GROUP":
            parts = [part.strip() for part in group.replace("×", "|").split("|")]
            first_part = parts[0].lower() if parts else group_lower

            if first_part in {"2", "2.0"} or "female" in first_part:
                sex_label = "Female"
            elif first_part in {"1", "1.0"} or "male" in first_part:
                sex_label = "Male"
            else:
                if "female" in group_lower:
                    sex_label = "Female"
                elif "male" in group_lower:
                    sex_label = "Male"
                else:
                    return None

            if "high income" in group_lower:
                income_label = "high income"
            elif "low income" in group_lower:
                income_label = "low income"
            else:
                return None

            return f"{sex_label}, {income_label}"

        return None

    df["display_group"] = df.apply(make_display_group, axis=1)
    df = df.dropna(subset=["display_group"]).copy()
    df = add_rate_percentages(df)

    order = [
        "<50, high education",
        "<50, low education",
        "≥50, high education",
        "≥50, low education",
        "Female, high income",
        "Female, low income",
        "Male, high income",
        "Male, low income",
    ]

    df["display_group"] = pd.Categorical(
        df["display_group"],
        categories=order,
        ordered=True,
    )
    df = df.sort_values("display_group")

    if df["display_group"].isna().any() or len(df) != len(order):
        found = df["display_group"].astype(str).tolist()
        raise ValueError(
            "Combined subgroup figure did not find exactly the expected eight groups. "
            f"Found: {found}"
        )

    y = np.arange(len(df))
    height = 0.30

    fig, ax = plt.subplots(figsize=FIGSIZE_COMBINED_COMPACT)

    fnr_bars = ax.barh(
        y - height / 2,
        df["fnr_pct"],
        height=height,
        label="False negative rate",
        color=COLORS["brfss_blue"],
    )

    fpr_bars = ax.barh(
        y + height / 2,
        df["fpr_pct"],
        height=height,
        label="False positive rate",
        color=COLORS["brfss_green"],
    )

    ax.set_yticks(y)
    ax.set_yticklabels(df["display_group"], fontsize=8.4)
    ax.invert_yaxis()

    ax.set_xlabel("Rate (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, ERROR_RATE_XLIM)

    add_group_separators(ax, [3.5])
    apply_common_axis_style(ax)

    # Percentages are intentionally kept for quick interpretability in the thesis.
    add_bar_labels(ax, fnr_bars, fmt="{:.1f}", suffix="%", x_offset=0.5, fontsize=7.0)
    add_bar_labels(ax, fpr_bars, fmt="{:.1f}", suffix="%", x_offset=0.5, fontsize=7.0)

    add_compact_legend(ax, loc="lower right")

    save_figure(
        fig,
        thesis_fig_dir / "figure_5_combined_subgroup_error_rates_thesis.png",
    )


# =========================
# OPTIONAL APPENDIX FIGURE
# Calibration curves
# =========================
def make_appendix_calibration_figure(output_dir: Path, thesis_fig_dir: Path) -> None:
    path = find_calibration_file(output_dir)

    if path is None:
        print("No calibration CSV found. Skipping appendix calibration figure.")
        return

    df = pd.read_csv(path)

    try:
        model_col, pred_col, frac_col = identify_calibration_columns(df)
    except ValueError as exc:
        print(f"Calibration file found but could not be parsed: {path}")
        print(f"Skipping appendix calibration figure. Reason: {exc}")
        return

    fig, ax = plt.subplots(figsize=FIGSIZE_CALIBRATION)

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle=(0, (4, 3)),
        linewidth=1.8,
        color=COLORS["gray"],
        label="Perfect calibration",
    )

    for model_name, group in df.groupby(model_col, sort=False):
        group = group.sort_values(pred_col)
        label = MODEL_LABELS.get(model_name, model_name)

        ax.plot(
            group[pred_col],
            group[frac_col],
            linewidth=2.0,
            marker="o",
            markersize=4.5,
            color=MODEL_COLORS.get(model_name, None),
            linestyle=MODEL_LINESTYLES.get(model_name, "-"),
            label=label,
        )

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    apply_common_line_style(ax)
    add_compact_legend(ax, loc="upper left")

    save_figure(fig, thesis_fig_dir / "appendix_calibration_curves_thesis.png")


# =========================
# MAIN
# =========================
def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        default="resit_outputs",
        help="Folder containing final resit output CSV files.",
    )
    parser.add_argument(
        "--zip-path",
        default="resit_outputs.zip",
        help="Optional zip file to extract if output-dir is missing.",
    )
    parser.add_argument(
        "--fig-dir",
        default=None,
        help="Optional custom folder for generated thesis figures.",
    )
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help="Skip optional appendix calibration figure.",
    )

    args = parser.parse_args()

    print(f"Running {SCRIPT_VERSION}")
    print("Generating thesis-ready figures for native 6-inch Word insertion.")
    print("Use Word captions for titles, not in-plot titles.")

    set_thesis_style()

    output_dir = Path(args.output_dir)
    zip_path = Path(args.zip_path)
    output_dir = maybe_extract_zip(zip_path, output_dir)

    thesis_fig_dir = Path(args.fig_dir) if args.fig_dir else output_dir / "figures_thesis"
    clean_existing_figures(thesis_fig_dir)

    make_pr_curve_figure(output_dir, thesis_fig_dir)
    make_feature_importance_figure(output_dir, thesis_fig_dir)
    make_subgroup_error_rates_figure(output_dir, thesis_fig_dir)
    make_combined_subgroup_error_rates_figure(output_dir, thesis_fig_dir)

    if not args.skip_calibration:
        make_appendix_calibration_figure(output_dir, thesis_fig_dir)

    print("\nDone. Generated thesis figures:")
    print("  - figure_2_pr_curves_thesis.png")
    print("  - figure_2_pr_curves_thesis.svg")
    print("  - figure_2_pr_curves_thesis.pdf")
    print("  - figure_3_feature_importance_thesis.png")
    print("  - figure_3_feature_importance_thesis.svg")
    print("  - figure_3_feature_importance_thesis.pdf")
    print("  - figure_4_subgroup_error_rates_thesis.png")
    print("  - figure_4_subgroup_error_rates_thesis.svg")
    print("  - figure_4_subgroup_error_rates_thesis.pdf")
    print("  - figure_5_combined_subgroup_error_rates_thesis.png")
    print("  - figure_5_combined_subgroup_error_rates_thesis.svg")
    print("  - figure_5_combined_subgroup_error_rates_thesis.pdf")

    if not args.skip_calibration:
        print("  - appendix_calibration_curves_thesis.png, if calibration data was found")
        print("  - appendix_calibration_curves_thesis.svg, if calibration data was found")
        print("  - appendix_calibration_curves_thesis.pdf, if calibration data was found")


if __name__ == "__main__":
    main()