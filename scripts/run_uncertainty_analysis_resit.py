"""
Uncertainty analysis for the DSS thesis resit.

"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


RANDOM_STATE = 42
N_BOOTSTRAP = 1000
N_SIMULATIONS = 10000
MODEL_NAME = "XGBoost"


# =========================
# Basic helpers
# =========================

def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return path


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return np.nan
    return numerator / denominator


def normalize_rate(value: float) -> float:
    """
    Convert percentages to proportions if needed.
    Example: 63.2 -> 0.632, but 0.632 stays 0.632.
    """
    if pd.isna(value):
        return np.nan
    value = float(value)
    return value / 100 if value > 1 else value


def percentile_interval(values: np.ndarray) -> tuple[float, float, float]:
    """Return mean, 2.5th percentile, and 97.5th percentile."""
    values = np.asarray(values, dtype=float)
    return (
        float(np.nanmean(values)),
        float(np.nanpercentile(values, 2.5)),
        float(np.nanpercentile(values, 97.5)),
    )


def format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def format_pp(value: float) -> str:
    return f"{value * 100:.1f} pp"


# =========================
# File detection
# =========================

def find_predictions_file(output_dir: Path) -> Path:
    candidate_paths = [
        output_dir / "models" / "test_probabilities_all_models_resit.csv",
        output_dir / "models" / "test_probabilities_resit.csv",
        output_dir / "models" / "test_predictions_all_models_resit.csv",
        output_dir / "models" / "test_predictions_resit.csv",
    ]

    for path in candidate_paths:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find test probabilities/predictions file in resit_outputs/models/."
    )


def find_test_results_file(output_dir: Path) -> Path:
    return require_file(output_dir / "models" / "test_results_resit.csv")


def find_subgroup_file(output_dir: Path, combined: bool = False) -> Path:
    subgroups_dir = output_dir / "subgroups"

    if combined:
        candidate_paths = [
            subgroups_dir / "combined_subgroup_metrics_with_distribution_resit.csv",
            subgroups_dir / "combined_subgroup_metrics_resit.csv",
            subgroups_dir / "all_subgroup_metrics_with_distribution_resit.csv",
        ]
    else:
        candidate_paths = [
            subgroups_dir / "individual_subgroup_metrics_with_distribution_resit.csv",
            subgroups_dir / "subgroup_metrics_best_model_resit.csv",
            subgroups_dir / "all_subgroup_metrics_with_distribution_resit.csv",
        ]

    for path in candidate_paths:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Could not find {'combined' if combined else 'individual'} subgroup metrics file."
    )


# =========================
# Column detection
# =========================

def detect_y_true_column(df: pd.DataFrame) -> str:
    candidates = [
        "y_true",
        "true_label",
        "target",
        "DIABETES_BINARY",
        "diabetes_binary",
        "diabetes",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    binary_cols = []
    for col in df.columns:
        values = set(df[col].dropna().unique())
        if values.issubset({0, 1, 0.0, 1.0}):
            binary_cols.append(col)

    if len(binary_cols) == 1:
        return binary_cols[0]

    raise ValueError(
        "Could not detect true-label column. Available columns: "
        f"{list(df.columns)}"
    )


def detect_probability_column(df: pd.DataFrame, model_name: str = MODEL_NAME) -> str:
    exact_candidates = [
        f"{model_name}_prob",
        f"{model_name}_probability",
        f"{model_name}_pred_proba",
        f"{model_name}_proba",
        f"prob_{model_name}",
        f"probability_{model_name}",
        f"pred_proba_{model_name}",
        model_name,
    ]

    for col in exact_candidates:
        if col in df.columns:
            return col

    model_lower = model_name.lower()
    fuzzy_candidates = []

    for col in df.columns:
        lower_col = col.lower()
        if model_lower in lower_col and any(
            token in lower_col for token in ["prob", "proba", "pred"]
        ):
            fuzzy_candidates.append(col)

    if len(fuzzy_candidates) == 1:
        return fuzzy_candidates[0]

    numeric_probability_cols = []
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        values = df[col].dropna()
        if values.empty:
            continue

        if values.between(0, 1).all():
            if col.lower() not in {
                "y_true",
                "true_label",
                "target",
                "diabetes_binary",
                "diabetes",
            }:
                numeric_probability_cols.append(col)

    if len(numeric_probability_cols) == 1:
        return numeric_probability_cols[0]

    raise ValueError(
        "Could not detect XGBoost probability column. Available columns: "
        f"{list(df.columns)}"
    )


def get_xgboost_threshold(test_results: pd.DataFrame) -> float:
    df = test_results.copy()

    if "model" not in df.columns:
        raise ValueError(
            "test_results_resit.csv must contain a 'model' column. "
            f"Available columns: {list(test_results.columns)}"
        )

    model_mask = df["model"].astype(str).str.lower() == MODEL_NAME.lower()
    df = df[model_mask].copy()

    if "threshold_label" in df.columns:
        tuned_mask = df["threshold_label"].astype(str).str.lower() == "tuned"
        if tuned_mask.any():
            df = df[tuned_mask].copy()

    if df.empty:
        raise ValueError("Could not find tuned XGBoost row in test_results_resit.csv.")

    threshold_cols = [
        "threshold",
        "Threshold",
        "threshold_used",
        "Threshold used",
        "selected_threshold",
        "tuned_threshold",
        "best_threshold",
    ]

    for col in threshold_cols:
        if col in df.columns:
            return float(df.iloc[0][col])

    raise ValueError(
        "Could not find threshold column in test_results_resit.csv. "
        f"Available columns: {list(test_results.columns)}"
    )


# =========================
# Overall XGBoost bootstrap
# =========================

def calculate_overall_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    fpr = safe_divide(fp, fp + tn)
    fnr = safe_divide(fn, fn + tp)

    return {
        "XGBoost ROC-AUC": roc_auc_score(y_true, y_prob),
        "XGBoost PR-AUC": average_precision_score(y_true, y_prob),
        "XGBoost Precision": precision,
        "XGBoost Recall/TPR": recall,
        "XGBoost F1": f1,
        "XGBoost FPR": fpr,
        "XGBoost FNR": fnr,
        "XGBoost Brier score": brier_score_loss(y_true, y_prob),
    }


def bootstrap_overall_metrics(
    predictions_df: pd.DataFrame,
    y_col: str,
    prob_col: str,
    threshold: float,
    n_bootstrap: int,
    random_state: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    y_true = predictions_df[y_col].to_numpy(dtype=int)
    y_prob = predictions_df[prob_col].to_numpy(dtype=float)

    point_estimates = calculate_overall_metrics(y_true, y_prob, threshold)
    bootstrap_values = {metric: [] for metric in point_estimates}

    n = len(y_true)

    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)

        y_true_sample = y_true[sample_idx]
        y_prob_sample = y_prob[sample_idx]

        if len(np.unique(y_true_sample)) < 2:
            continue

        sample_metrics = calculate_overall_metrics(
            y_true_sample,
            y_prob_sample,
            threshold,
        )

        for metric, value in sample_metrics.items():
            bootstrap_values[metric].append(value)

    rows = []

    for metric, estimate in point_estimates.items():
        mean_boot, ci_lower, ci_upper = percentile_interval(
            np.array(bootstrap_values[metric])
        )

        rows.append(
            {
                "metric": metric,
                "estimate": estimate,
                "bootstrap_mean": mean_boot,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "interval_type": "respondent_level_bootstrap",
                "n_resamples": n_bootstrap,
            }
        )

    return pd.DataFrame(rows)


# =========================
# Subgroup gap uncertainty
# =========================

def detect_subgroup_columns(df: pd.DataFrame) -> tuple[str, str, str, str, str, str]:
    """
    Returns:
    subgroup column, group column, N column, cases column, recall column, FPR column.
    """
    if "subgroup" not in df.columns:
        raise ValueError(f"Subgroup file must contain 'subgroup'. Columns: {list(df.columns)}")

    if "group" not in df.columns:
        raise ValueError(f"Subgroup file must contain 'group'. Columns: {list(df.columns)}")

    def pick(candidates: list[str], label: str) -> str:
        for col in candidates:
            if col in df.columns:
                return col
        raise ValueError(f"Could not find {label} column. Available columns: {list(df.columns)}")

    n_col = pick(["N", "n", "support", "Support"], "N/support")
    cases_col = pick(["Cases", "cases", "positive_cases", "positives"], "positive cases")
    recall_col = pick(["recall", "Recall", "tpr", "TPR"], "recall/TPR")
    fpr_col = pick(["fpr", "FPR", "false_positive_rate"], "FPR")

    return "subgroup", "group", n_col, cases_col, recall_col, fpr_col


def prepare_subgroup_counts(df: pd.DataFrame) -> pd.DataFrame:
    subgroup_col, group_col, n_col, cases_col, recall_col, fpr_col = detect_subgroup_columns(df)

    out = df[[subgroup_col, group_col, n_col, cases_col, recall_col, fpr_col]].copy()
    out.columns = ["subgroup", "group", "n", "cases", "recall", "fpr"]

    out["n"] = out["n"].astype(float).round().astype(int)
    out["cases"] = out["cases"].astype(float).round().astype(int)
    out["negatives"] = out["n"] - out["cases"]

    out["recall"] = out["recall"].apply(normalize_rate)
    out["fpr"] = out["fpr"].apply(normalize_rate)

    if (out["cases"] < 0).any() or (out["negatives"] < 0).any():
        raise ValueError("Invalid subgroup counts: cases or negatives below zero.")

    return out


def calculate_point_gaps(group_df: pd.DataFrame) -> dict[str, float]:
    recall_gap = group_df["recall"].max() - group_df["recall"].min()
    fpr_gap = group_df["fpr"].max() - group_df["fpr"].min()
    eo_gap = max(recall_gap, fpr_gap)

    return {
        "recall_tpr_gap": recall_gap,
        "fpr_gap": fpr_gap,
        "eo_gap": eo_gap,
    }


def simulate_gap_intervals_for_comparison(
    group_df: pd.DataFrame,
    n_simulations: int,
    rng: np.random.Generator,
) -> dict[str, tuple[float, float, float]]:
    recall_gaps = []
    fpr_gaps = []
    eo_gaps = []

    positives = group_df["cases"].to_numpy(dtype=int)
    negatives = group_df["negatives"].to_numpy(dtype=int)
    recall_probs = group_df["recall"].to_numpy(dtype=float)
    fpr_probs = group_df["fpr"].to_numpy(dtype=float)

    for _ in range(n_simulations):
        tp = rng.binomial(positives, recall_probs)
        fp = rng.binomial(negatives, fpr_probs)

        simulated_recall = np.array(
            [safe_divide(tp_i, pos_i) for tp_i, pos_i in zip(tp, positives)],
            dtype=float,
        )

        simulated_fpr = np.array(
            [safe_divide(fp_i, neg_i) for fp_i, neg_i in zip(fp, negatives)],
            dtype=float,
        )

        recall_gap = np.nanmax(simulated_recall) - np.nanmin(simulated_recall)
        fpr_gap = np.nanmax(simulated_fpr) - np.nanmin(simulated_fpr)
        eo_gap = max(recall_gap, fpr_gap)

        recall_gaps.append(recall_gap)
        fpr_gaps.append(fpr_gap)
        eo_gaps.append(eo_gap)

    return {
        "recall_tpr_gap": percentile_interval(np.array(recall_gaps)),
        "fpr_gap": percentile_interval(np.array(fpr_gaps)),
        "eo_gap": percentile_interval(np.array(eo_gaps)),
    }


def subgroup_gap_intervals(
    counts_df: pd.DataFrame,
    n_simulations: int,
    random_state: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    rows = []

    for comparison, group_df in counts_df.groupby("subgroup", sort=False):
        point_gaps = calculate_point_gaps(group_df)
        interval_results = simulate_gap_intervals_for_comparison(
            group_df=group_df,
            n_simulations=n_simulations,
            rng=rng,
        )

        for metric_name, estimate in point_gaps.items():
            simulation_mean, ci_lower, ci_upper = interval_results[metric_name]

            rows.append(
                {
                    "comparison": comparison,
                    "metric": metric_name,
                    "estimate": estimate,
                    "simulation_mean": simulation_mean,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "interval_type": "binomial_simulation_from_aggregate_counts",
                    "n_simulations": n_simulations,
                }
            )

    return pd.DataFrame(rows)


# =========================
# Thesis-ready selected table
# =========================

def make_selected_thesis_table(
    overall_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
) -> pd.DataFrame:
    selected_rows = []

    selected_overall = [
        "XGBoost ROC-AUC",
        "XGBoost PR-AUC",
        "XGBoost F1",
        "XGBoost Recall/TPR",
    ]

    for metric in selected_overall:
        row = overall_df.loc[overall_df["metric"] == metric].iloc[0]

        if metric in {"XGBoost ROC-AUC", "XGBoost PR-AUC", "XGBoost F1"}:
            estimate = f"{row['estimate']:.3f}"
            interval = f"{row['ci_lower']:.3f}–{row['ci_upper']:.3f}"
        else:
            estimate = format_percent(row["estimate"])
            interval = f"{format_percent(row['ci_lower'])}–{format_percent(row['ci_upper'])}"

        selected_rows.append(
            {
                "Metric": metric,
                "Estimate": estimate,
                "95% interval": interval,
                "Interval method": "Bootstrap",
            }
        )

    selected_subgroup = [
        ("AGE_EDUCATION_GROUP", "recall_tpr_gap", "Age × education Recall/TPR gap"),
        ("AGE_EDUCATION_GROUP", "fpr_gap", "Age × education FPR gap"),
        ("AGE_EDUCATION_GROUP", "eo_gap", "Age × education EO gap"),
        ("SEX_INCOME_GROUP", "eo_gap", "Sex × income EO gap"),
    ]

    for comparison, metric, label in selected_subgroup:
        mask = (
            (subgroup_df["comparison"] == comparison)
            & (subgroup_df["metric"] == metric)
        )

        if not mask.any():
            print(f"Warning: could not find {comparison} / {metric} for thesis table.")
            continue

        row = subgroup_df.loc[mask].iloc[0]

        selected_rows.append(
            {
                "Metric": label,
                "Estimate": format_pp(row["estimate"]),
                "95% interval": f"{format_pp(row['ci_lower'])}–{format_pp(row['ci_upper'])}",
                "Interval method": "Binomial simulation",
            }
        )

    return pd.DataFrame(selected_rows)


# =========================
# Main
# =========================

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        default="resit_outputs",
        help="Path to the resit_outputs folder.",
    )

    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=N_BOOTSTRAP,
        help="Number of bootstrap resamples for overall test metrics.",
    )

    parser.add_argument(
        "--n-simulations",
        type=int,
        default=N_SIMULATIONS,
        help="Number of binomial simulations for subgroup gap metrics.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Random seed.",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    uncertainty_dir = output_dir / "uncertainty"
    uncertainty_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = find_predictions_file(output_dir)
    test_results_path = find_test_results_file(output_dir)

    print(f"Using predictions file: {predictions_path}")
    print(f"Using test results file: {test_results_path}")

    predictions_df = pd.read_csv(predictions_path)
    test_results_df = pd.read_csv(test_results_path)

    y_col = detect_y_true_column(predictions_df)
    prob_col = detect_probability_column(predictions_df, MODEL_NAME)
    threshold = get_xgboost_threshold(test_results_df)

    print(f"Detected y_true column: {y_col}")
    print(f"Detected probability column: {prob_col}")
    print(f"Detected XGBoost tuned threshold: {threshold:.3f}")

    print("\nCalculating respondent-level bootstrap intervals for overall XGBoost metrics...")
    overall_uncertainty = bootstrap_overall_metrics(
        predictions_df=predictions_df,
        y_col=y_col,
        prob_col=prob_col,
        threshold=threshold,
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
    )

    overall_path = uncertainty_dir / "overall_xgboost_bootstrap_uncertainty_resit.csv"
    overall_uncertainty.to_csv(overall_path, index=False)
    print(f"Saved: {overall_path}")

    individual_path = find_subgroup_file(output_dir, combined=False)
    combined_path = find_subgroup_file(output_dir, combined=True)

    print(f"\nUsing individual subgroup file: {individual_path}")
    print(f"Using combined subgroup file: {combined_path}")

    individual_counts = prepare_subgroup_counts(pd.read_csv(individual_path))
    combined_counts = prepare_subgroup_counts(pd.read_csv(combined_path))

    individual_counts = individual_counts[
        individual_counts["subgroup"].isin(["AGE_GROUP", "INCOME_GROUP"])
    ].copy()

    combined_counts = combined_counts[
        combined_counts["subgroup"].isin(["AGE_EDUCATION_GROUP", "SEX_INCOME_GROUP"])
    ].copy()

    all_counts = pd.concat([individual_counts, combined_counts], ignore_index=True)

    print("\nCalculating binomial simulation intervals for selected subgroup gaps...")
    subgroup_uncertainty = subgroup_gap_intervals(
        counts_df=all_counts,
        n_simulations=args.n_simulations,
        random_state=args.random_state,
    )

    subgroup_path = uncertainty_dir / "subgroup_gap_binomial_uncertainty_resit.csv"
    subgroup_uncertainty.to_csv(subgroup_path, index=False)
    print(f"Saved: {subgroup_path}")

    selected_table = make_selected_thesis_table(
        overall_df=overall_uncertainty,
        subgroup_df=subgroup_uncertainty,
    )

    selected_path = uncertainty_dir / "selected_uncertainty_table_for_thesis_resit.csv"
    selected_table.to_csv(selected_path, index=False)
    print(f"Saved: {selected_path}")

    print("\nSelected thesis table:")
    print(selected_table.to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()