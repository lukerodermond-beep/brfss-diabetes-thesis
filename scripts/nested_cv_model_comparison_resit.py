"""
Nested cross-validation robustness check for the DSS thesis resit analysis.

"""

import os
import json
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scipy.stats import ttest_rel, wilcoxon

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# ============================================================
# CONFIG
# ============================================================

DATA_PATH = "modeling_dataset_resit.csv"
OUTPUT_DIR = os.path.join("resit_outputs", "nested_cv")

RANDOM_STATE = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3
THRESHOLD_FOLDS = 5
N_ITER = 12

POSSIBLE_TARGET_COLS = [
    "TARGET_BIN",
    "diabetes",
    "DIABETES",
    "diabetes_binary",
    "DIABETES_BINARY",
    "target",
    "TARGET",
    "DIABETES_STATUS",
    "diabetes_status",
]

POSSIBLE_NUMERIC_COLS = [
    "AGE",
    "age",
    "_AGE80",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_target_column(df: pd.DataFrame) -> str:
    for col in POSSIBLE_TARGET_COLS:
        if col in df.columns:
            return col
    raise ValueError(
        "Could not automatically find target column. "
        f"Available columns are: {list(df.columns)}."
    )


def get_feature_columns(df: pd.DataFrame, target_col: str):
    feature_cols = [c for c in df.columns if c != target_col]
    numeric_cols = [c for c in feature_cols if c in POSSIBLE_NUMERIC_COLS]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return feature_cols, numeric_cols, categorical_cols


def make_onehot_encoder():
    """Compatibility helper for different scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(numeric_cols, categorical_cols):
    transformers = []

    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))

    if categorical_cols:
        transformers.append(("cat", make_onehot_encoder(), categorical_cols))

    return ColumnTransformer(transformers=transformers)


def choose_best_threshold(y_true, y_prob):
    thresholds = np.arange(0.05, 0.96, 0.01)
    best_threshold = 0.50
    best_f1 = -1.0

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return float(round(best_threshold, 2)), float(best_f1)


def compute_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan

    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fpr": fpr,
        "fnr": fnr,
        "threshold": threshold,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "predicted_positive_rate": float(np.mean(y_pred)),
    }


def make_models_and_param_spaces(scale_pos_weight):
    models = {}

    lr = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
        random_state=RANDOM_STATE,
    )
    lr_params = {
        "model__C": np.logspace(-3, 2, 20),
    }
    models["LogisticRegression_baseline"] = (lr, lr_params)

    rf = RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_params = {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 5, 10, 15, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    }
    models["RandomForest"] = (rf, rf_params)

    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
    )
    xgb_params = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 1.0],
        "model__reg_lambda": [0.5, 1.0, 2.0, 5.0],
    }
    models["XGBoost"] = (xgb, xgb_params)

    return models


def safe_test_pair(x_scores, y_scores):
    x_scores = pd.Series(x_scores).astype(float)
    y_scores = pd.Series(y_scores).astype(float)

    try:
        t_stat, t_p = ttest_rel(x_scores, y_scores)
    except Exception:
        t_stat, t_p = np.nan, np.nan

    try:
        w_stat, w_p = wilcoxon(x_scores, y_scores)
    except Exception:
        w_stat, w_p = np.nan, np.nan

    return t_stat, t_p, w_stat, w_p


# ============================================================
# MAIN SCRIPT
# ============================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    started_at = datetime.now().isoformat(timespec="seconds")
    print("Loading corrected resit dataset...")
    print(f"Data path: {DATA_PATH}")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Run create_modeling_dataset_resit_v2.py first."
        )

    df = pd.read_csv(DATA_PATH)
    target_col = find_target_column(df)
    feature_cols, numeric_cols, categorical_cols = get_feature_columns(df, target_col)

    X = df[feature_cols]
    y = df[target_col].astype(int)

    print(f"Dataset shape: {df.shape}")
    print(f"Target column: {target_col}")
    print(f"Target prevalence: {y.mean():.4f}")
    print(f"Numeric columns: {numeric_cols}")
    print(f"Categorical columns: {categorical_cols}")

    outer_cv = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    threshold_cv = StratifiedKFold(n_splits=THRESHOLD_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    all_results = []
    fold_distribution_rows = []

    for outer_fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        print("\n" + "=" * 72)
        print(f"Outer fold {outer_fold}/{OUTER_FOLDS}")
        print("=" * 72)

        X_train_outer = X.iloc[train_idx]
        X_test_outer = X.iloc[test_idx]
        y_train_outer = y.iloc[train_idx]
        y_test_outer = y.iloc[test_idx]

        train_pos = int(y_train_outer.sum())
        train_neg = int(len(y_train_outer) - train_pos)
        test_pos = int(y_test_outer.sum())
        test_neg = int(len(y_test_outer) - test_pos)
        scale_pos_weight = train_neg / train_pos

        fold_distribution_rows.append({
            "outer_fold": outer_fold,
            "train_n": int(len(y_train_outer)),
            "train_positive_cases": train_pos,
            "train_prevalence": float(y_train_outer.mean()),
            "test_n": int(len(y_test_outer)),
            "test_positive_cases": test_pos,
            "test_prevalence": float(y_test_outer.mean()),
            "scale_pos_weight": float(scale_pos_weight),
        })

        print(f"Outer train n={len(y_train_outer)}, positives={train_pos}, prevalence={y_train_outer.mean():.4f}")
        print(f"Outer test  n={len(y_test_outer)}, positives={test_pos}, prevalence={y_test_outer.mean():.4f}")
        print(f"scale_pos_weight={scale_pos_weight:.3f}")

        models = make_models_and_param_spaces(scale_pos_weight)

        for model_name, (base_model, param_space) in models.items():
            print(f"\nRunning nested CV robustness check for: {model_name}")

            pipeline = Pipeline([
                ("preprocess", make_preprocessor(numeric_cols, categorical_cols)),
                ("model", base_model),
            ])

            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=param_space,
                n_iter=N_ITER,
                scoring="roc_auc",
                cv=inner_cv,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=0,
            )

            search.fit(X_train_outer, y_train_outer)
            best_estimator = search.best_estimator_

            print(f"Best inner ROC-AUC: {search.best_score_:.4f}")
            print(f"Best params: {search.best_params_}")

            print("Selecting threshold using OOF probabilities from outer training data...")
            oof_probs = cross_val_predict(
                clone(best_estimator),
                X_train_outer,
                y_train_outer,
                cv=threshold_cv,
                method="predict_proba",
                n_jobs=-1,
            )[:, 1]

            best_threshold, best_oof_f1 = choose_best_threshold(y_train_outer, oof_probs)
            print(f"Selected threshold: {best_threshold:.2f}")
            print(f"OOF F1 at selected threshold: {best_oof_f1:.4f}")

            best_estimator.fit(X_train_outer, y_train_outer)
            test_probs = best_estimator.predict_proba(X_test_outer)[:, 1]
            metrics = compute_metrics(y_test_outer, test_probs, best_threshold)

            result = {
                "outer_fold": outer_fold,
                "model": model_name,
                "inner_best_roc_auc": float(search.best_score_),
                "oof_threshold_f1": float(best_oof_f1),
                "best_params_json": json.dumps(search.best_params_, sort_keys=True),
                **metrics,
            }
            all_results.append(result)

            print(
                f"Outer test ROC-AUC={metrics['roc_auc']:.4f}, "
                f"PR-AUC={metrics['pr_auc']:.4f}, "
                f"F1={metrics['f1']:.4f}, "
                f"Precision={metrics['precision']:.4f}, "
                f"Recall={metrics['recall']:.4f}, "
                f"FPR={metrics['fpr']:.4f}, "
                f"FNR={metrics['fnr']:.4f}"
            )

    results_df = pd.DataFrame(all_results)
    fold_dist_df = pd.DataFrame(fold_distribution_rows)

    outer_path = os.path.join(OUTPUT_DIR, "nested_cv_outer_fold_results_resit.csv")
    results_df.to_csv(outer_path, index=False)

    fold_dist_path = os.path.join(OUTPUT_DIR, "nested_cv_fold_distribution_resit.csv")
    fold_dist_df.to_csv(fold_dist_path, index=False)

    summary = (
        results_df.groupby("model")
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            fpr_mean=("fpr", "mean"),
            fpr_std=("fpr", "std"),
            fnr_mean=("fnr", "mean"),
            fnr_std=("fnr", "std"),
            threshold_mean=("threshold", "mean"),
            threshold_std=("threshold", "std"),
            predicted_positive_rate_mean=("predicted_positive_rate", "mean"),
            predicted_positive_rate_std=("predicted_positive_rate", "std"),
        )
        .reset_index()
    )

    # Rank stability by metric within each outer fold.
    rank_rows = []
    for metric in ["roc_auc", "pr_auc", "f1", "precision", "recall"]:
        for outer_fold, fold_df in results_df.groupby("outer_fold"):
            ranked = fold_df.sort_values(metric, ascending=False).reset_index(drop=True)
            for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
                rank_rows.append({
                    "metric": metric,
                    "outer_fold": int(outer_fold),
                    "rank": rank,
                    "model": row["model"],
                    "value": float(row[metric]),
                })
    rank_df = pd.DataFrame(rank_rows)

    winning_counts = (
        rank_df[rank_df["rank"] == 1]
        .groupby(["metric", "model"])
        .size()
        .reset_index(name="n_outer_folds_ranked_first")
    )

    rank_stability_path = os.path.join(OUTPUT_DIR, "nested_cv_rank_stability_resit.csv")
    rank_df.to_csv(rank_stability_path, index=False)

    winning_counts_path = os.path.join(OUTPUT_DIR, "nested_cv_winning_model_counts_resit.csv")
    winning_counts.to_csv(winning_counts_path, index=False)

    summary_path = os.path.join(OUTPUT_DIR, "nested_cv_summary_resit.csv")
    summary.to_csv(summary_path, index=False)

    paired_rows = []
    for metric in ["roc_auc", "pr_auc", "f1", "precision", "recall", "fpr", "fnr"]:
        pivot = results_df.pivot(index="outer_fold", columns="model", values=metric)
        if "XGBoost" not in pivot.columns:
            continue

        for comparison_model in ["LogisticRegression_baseline", "RandomForest"]:
            if comparison_model not in pivot.columns:
                continue

            xgb_scores = pivot["XGBoost"]
            other_scores = pivot[comparison_model]
            diff = xgb_scores - other_scores
            t_stat, t_p, w_stat, w_p = safe_test_pair(xgb_scores, other_scores)

            paired_rows.append({
                "metric": metric,
                "comparison": f"XGBoost - {comparison_model}",
                "xgboost_mean": float(xgb_scores.mean()),
                "other_mean": float(other_scores.mean()),
                "mean_difference": float(diff.mean()),
                "std_difference": float(diff.std()),
                "paired_t_statistic": float(t_stat) if pd.notna(t_stat) else np.nan,
                "paired_t_p_value": float(t_p) if pd.notna(t_p) else np.nan,
                "wilcoxon_statistic": float(w_stat) if pd.notna(w_stat) else np.nan,
                "wilcoxon_p_value": float(w_p) if pd.notna(w_p) else np.nan,
                "note": "Exploratory paired tests across five outer folds; interpret cautiously due to small number of folds.",
            })

    paired_df = pd.DataFrame(paired_rows)
    paired_path = os.path.join(OUTPUT_DIR, "nested_cv_pairwise_tests_resit.csv")
    paired_df.to_csv(paired_path, index=False)

    finished_at = datetime.now().isoformat(timespec="seconds")
    run_summary = pd.DataFrame([
        {
            "script": "nested_cv_model_comparison_resit.py",
            "purpose": "Nested cross-validation robustness check for model-ranking stability on the corrected resit analytical sample; held-out test set remains the primary final evaluation.",
            "data_path": DATA_PATH,
            "dataset_n": int(len(df)),
            "target_positive_cases": int(y.sum()),
            "target_prevalence": float(y.mean()),
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "threshold_folds": THRESHOLD_FOLDS,
            "n_iter_randomized_search": N_ITER,
            "random_state": RANDOM_STATE,
            "started_at": started_at,
            "finished_at": finished_at,
        }
    ])
    run_summary_path = os.path.join(OUTPUT_DIR, "nested_cv_run_summary_resit.csv")
    run_summary.to_csv(run_summary_path, index=False)

    print("\nNested CV summary:")
    print(summary.round(4))
    print("\nWinning model counts by metric:")
    print(winning_counts)
    print("\nPairwise tests:")
    print(paired_df.round(4))

    print("\nDone. Nested CV robustness-check outputs saved in:")
    print(os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()
