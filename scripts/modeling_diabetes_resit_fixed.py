"""
Resit modeling pipeline — BRFSS 2023 self-reported diagnosed diabetes status.

Important
---------
The target represents self-reported diagnosed diabetes status from BRFSS, not
clinically verified diabetes based on biomarkers or medical records.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve

from xgboost import XGBClassifier


# -----------------------------
# 0) CONFIG
# -----------------------------
warnings.filterwarnings("ignore")

POSSIBLE_DATA_FILES = [
    Path("resit_outputs/data/modeling_dataset_resit.csv"),
    Path("modeling_dataset_resit.csv"),
]

OUT_ROOT = Path("resit_outputs")
OUT_MODELS = OUT_ROOT / "models"
OUT_SUBGROUPS = OUT_ROOT / "subgroups"
OUT_FIGURES = OUT_ROOT / "figures"
OUT_MODELS.mkdir(parents=True, exist_ok=True)
OUT_SUBGROUPS.mkdir(parents=True, exist_ok=True)
OUT_FIGURES.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS_CV = 5
N_ITER_SEARCH = 12

TARGET_COL = "TARGET_BIN"
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


# -----------------------------
# 1) UTILITY FUNCTIONS
# -----------------------------
def find_data_file(paths: Iterable[Path]) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not find modeling_dataset_resit.csv. Expected one of:\n"
        + "\n".join(str(p) for p in paths)
    )


def pick_threshold_max_f1(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> tuple[float, float]:
    """Pick threshold that maximizes F1 on provided probabilities."""
    best_t = 0.50
    best_f1 = -1.0
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)
    return best_t, best_f1


def confusion_counts_and_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return confusion counts and common error rates."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr": float(fpr) if pd.notna(fpr) else np.nan,
        "fnr": float(fnr) if pd.notna(fnr) else np.nan,
        "specificity": float(specificity) if pd.notna(specificity) else np.nan,
        "npv": float(npv) if pd.notna(npv) else np.nan,
    }


def metrics_from_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute threshold-independent and threshold-dependent metrics."""
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = np.nan
    pr_auc = np.nan
    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    brier = brier_score_loss(y_true, y_prob)

    out = {
        "roc_auc": float(roc_auc) if pd.notna(roc_auc) else np.nan,
        "pr_auc": float(pr_auc) if pd.notna(pr_auc) else np.nan,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier_score": float(brier),
    }
    out.update(confusion_counts_and_rates(y_true, y_pred))
    return out


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray, auc_type: str) -> float:
    """Safely compute ROC-AUC or PR-AUC only when both classes exist."""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return np.nan
    if auc_type == "roc":
        return float(roc_auc_score(y_true, y_prob))
    if auc_type == "pr":
        return float(average_precision_score(y_true, y_prob))
    raise ValueError("auc_type must be 'roc' or 'pr'")


def make_group_labels(df_in: pd.DataFrame) -> pd.DataFrame:
    """Add subgroup labels without globally filtering rows."""
    df = df_in.copy()

    # Age group used for subgroup analysis.
    df["AGE_GROUP"] = np.where(df["AGE"].astype(float) < 50, "Young (<50)", "Old (>=50)")

    # Education group: 1-4 low, 5-6 high, 9 unknown/refused.
    edu = pd.to_numeric(df["EDUCATION"], errors="coerce")
    df["EDUCATION_GROUP"] = np.nan
    df.loc[edu.isin([1, 2, 3, 4]), "EDUCATION_GROUP"] = "Low education"
    df.loc[edu.isin([5, 6]), "EDUCATION_GROUP"] = "High education"

    # Income group: 1-5 low, 6+ high. Assumes non-informative income codes were removed earlier.
    inc = pd.to_numeric(df["INCOME"], errors="coerce")
    df["INCOME_GROUP"] = np.nan
    df.loc[inc <= 5, "INCOME_GROUP"] = "Low income"
    df.loc[inc >= 6, "INCOME_GROUP"] = "High income"

    # Combined subgroups. Rows with missing components remain missing for that combined subgroup only.
    df["AGE_EDUCATION_GROUP"] = np.where(
        df["EDUCATION_GROUP"].notna(),
        df["AGE_GROUP"].astype(str) + " | " + df["EDUCATION_GROUP"].astype(str),
        np.nan,
    )
    df["SEX_INCOME_GROUP"] = np.where(
        df["INCOME_GROUP"].notna(),
        df["SEX"].astype(str) + " | " + df["INCOME_GROUP"].astype(str),
        np.nan,
    )
    return df


def subgroup_metrics_from_df(
    df_test: pd.DataFrame,
    subgroup_cols: list[str],
    target_col: str = TARGET_COL,
    prob_col: str = "y_prob",
    pred_col: str = "y_pred",
) -> pd.DataFrame:
    """Compute expanded subgroup performance metrics with distribution context."""
    rows = []

    for col in subgroup_cols:
        if col not in df_test.columns:
            continue

        for group_value, sub_df in df_test.groupby(col, dropna=True):
            y_true = sub_df[target_col].astype(int).to_numpy()
            y_prob = sub_df[prob_col].astype(float).to_numpy()
            y_pred = sub_df[pred_col].astype(int).to_numpy()

            support = int(len(y_true))
            positives = int(y_true.sum())
            negatives = int(support - positives)
            predicted_positives = int(y_pred.sum())

            prevalence = positives / support if support > 0 else np.nan
            predicted_positive_rate = predicted_positives / support if support > 0 else np.nan

            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            rates = confusion_counts_and_rates(y_true, y_pred)

            rows.append({
                "subgroup": col,
                "group": str(group_value),
                "support": support,
                "positive_cases": positives,
                "negative_cases": negatives,
                "prevalence_diabetes": float(prevalence) if pd.notna(prevalence) else np.nan,
                "predicted_positive_cases": predicted_positives,
                "predicted_positive_rate": float(predicted_positive_rate) if pd.notna(predicted_positive_rate) else np.nan,
                "roc_auc": safe_auc(y_true, y_prob, "roc"),
                "pr_auc": safe_auc(y_true, y_prob, "pr"),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                **rates,
            })

    return pd.DataFrame(rows)


def make_fairness_gap_summary(subgroup_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create data-driven fairness-relevant gap summary.

    These are descriptive performance/distribution gaps, not causal evidence of bias.
    """
    metrics = [
        "recall",                 # equal-opportunity / sensitivity dimension
        "fnr",                    # missed-positive error-rate dimension
        "fpr",                    # false-alarm error-rate dimension
        "precision",              # predictive parity-related dimension
        "f1",
        "pr_auc",                 # threshold-independent positive-class discrimination
        "roc_auc",
        "prevalence_diabetes",    # data distribution context
        "predicted_positive_rate", # prediction distribution context
    ]

    rows = []
    for subgroup_name, sdf in subgroup_df.groupby("subgroup"):
        for metric in metrics:
            # Build a unique column list. This prevents duplicate column selection when
            # metric == "prevalence_diabetes", which otherwise returns a DataFrame
            # instead of a scalar and breaks reproducibility.
            keep_cols = ["group", "support", "positive_cases", "prevalence_diabetes"]
            if metric not in keep_cols:
                keep_cols.append(metric)

            vals = sdf[keep_cols].copy()
            vals = vals.dropna(subset=[metric])
            if len(vals) < 2:
                continue

            vals[metric] = pd.to_numeric(vals[metric], errors="coerce")
            vals = vals.dropna(subset=[metric])
            if len(vals) < 2:
                continue

            max_row = vals.loc[vals[metric].idxmax()]
            min_row = vals.loc[vals[metric].idxmin()]
            highest_value = float(max_row[metric])
            lowest_value = float(min_row[metric])
            gap = highest_value - lowest_value

            rows.append({
                "subgroup": subgroup_name,
                "metric": metric,
                "highest_group": str(max_row["group"]),
                "highest_value": highest_value,
                "highest_group_support": int(max_row["support"]),
                "highest_group_positive_cases": int(max_row["positive_cases"]),
                "highest_group_prevalence": float(max_row["prevalence_diabetes"]),
                "lowest_group": str(min_row["group"]),
                "lowest_value": lowest_value,
                "lowest_group_support": int(min_row["support"]),
                "lowest_group_positive_cases": int(min_row["positive_cases"]),
                "lowest_group_prevalence": float(min_row["prevalence_diabetes"]),
                "absolute_gap": float(gap),
                "interpretation_note": "Descriptive gap; does not establish causal bias or definitive unfairness.",
            })
    return pd.DataFrame(rows)


def map_back_to_original(feature_name: str, categorical_features: list[str]) -> str:
    if feature_name.startswith("num__"):
        return feature_name.replace("num__", "")
    if feature_name.startswith("cat__"):
        stripped = feature_name.replace("cat__", "")
        for col in categorical_features:
            if stripped.startswith(col + "_"):
                return col
        return stripped
    return feature_name


# -----------------------------
# 2) LOAD DATA
# -----------------------------
DATA_FILE = find_data_file(POSSIBLE_DATA_FILES)
print(f"Loading resit modeling dataset: {DATA_FILE}")
df = pd.read_csv(DATA_FILE)
print("Dataset shape:", df.shape)

if TARGET_COL not in df.columns:
    raise ValueError(f"Expected target column '{TARGET_COL}' not found in {DATA_FILE}.")

df[TARGET_COL] = df[TARGET_COL].astype(int)
print("Target distribution:\n", df[TARGET_COL].value_counts())
print("Target prevalence:", round(df[TARGET_COL].mean(), 4))

# Save basic modeling dataset summary.
pd.DataFrame({
    "metric": ["dataset_file", "n_rows", "n_columns", "positive_cases", "prevalence"],
    "value": [str(DATA_FILE), len(df), df.shape[1], int(df[TARGET_COL].sum()), float(df[TARGET_COL].mean())],
}).to_csv(OUT_MODELS / "modeling_dataset_summary_resit.csv", index=False)

feature_cols = [c for c in df.columns if c != TARGET_COL]
X = df[feature_cols].copy()
y = df[TARGET_COL].copy()

numeric_features = [c for c in feature_cols if c.upper() == "AGE"]
categorical_features = [c for c in feature_cols if c not in numeric_features]


# -----------------------------
# 3) TRAIN/TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

split_summary = pd.DataFrame([
    {
        "split": "train",
        "n": int(len(y_train)),
        "positive_cases": int(y_train.sum()),
        "prevalence": float(y_train.mean()),
    },
    {
        "split": "test",
        "n": int(len(y_test)),
        "positive_cases": int(y_test.sum()),
        "prevalence": float(y_test.mean()),
    },
])
split_summary.to_csv(OUT_MODELS / "train_test_split_summary_resit.csv", index=False)

print(f"Train size: {X_train.shape}; Test size: {X_test.shape}")
print(split_summary)

n_pos = int((y_train == 1).sum())
n_neg = int((y_train == 0).sum())
scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0


# -----------------------------
# 4) PREPROCESSOR AND MODELS
# -----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline(steps=[("scaler", StandardScaler())]), numeric_features),
        ("cat", Pipeline(steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
    ],
    remainder="drop",
)

models = {
    "LogisticRegression_baseline": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=RANDOM_STATE,
    ),
    "RandomForest": RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
    ),
    "XGBoost": XGBClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
    ),
}

param_spaces = {
    "LogisticRegression_baseline": {
        "model__C": np.logspace(-2, 1, 10),
    },
    "RandomForest": {
        "model__n_estimators": [300, 500, 800],
        "model__max_depth": [None, 6, 10, 14],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__min_samples_split": [2, 5, 10],
    },
    "XGBoost": {
        "model__n_estimators": [300, 500, 800],
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.9, 1.0],
        "model__reg_lambda": [0.5, 1.0, 2.0],
    },
}

cv = StratifiedKFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=RANDOM_STATE)


# -----------------------------
# 5) TUNING + OOF THRESHOLD SELECTION
# -----------------------------
print("\nTuning models and selecting thresholds from OOF training probabilities...")

oof_summary_rows: list[dict] = []
best_params: dict = {}
fitted_pipes: dict[str, Pipeline] = {}
chosen_thresholds: dict[str, float] = {}
oof_prob_outputs: dict[str, np.ndarray] = {}


def fit_oof_and_threshold(model_name: str, base_model) -> tuple[Pipeline, float, dict, np.ndarray]:
    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", base_model),
    ])

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_spaces[model_name],
        n_iter=N_ITER_SEARCH,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    search.fit(X_train, y_train)

    best_pipe: Pipeline = search.best_estimator_
    best_params[model_name] = search.best_params_

    oof_prob = np.zeros(len(X_train), dtype=float)
    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        fold_pipe = clone(best_pipe)
        fold_pipe.fit(X_tr, y_tr)
        oof_prob[val_idx] = fold_pipe.predict_proba(X_va)[:, 1]

    oof_y = y_train.to_numpy()
    chosen_t, chosen_f1 = pick_threshold_max_f1(oof_y, oof_prob, THRESHOLDS)

    tuned_metrics = metrics_from_probs(oof_y, oof_prob, chosen_t)
    default_metrics = metrics_from_probs(oof_y, oof_prob, 0.50)

    best_pipe.fit(X_train, y_train)

    oof_info = {
        "threshold_tuned": float(chosen_t),
        "oof_f1_at_selected_threshold": float(chosen_f1),
        "oof_roc_auc": tuned_metrics["roc_auc"],
        "oof_pr_auc": tuned_metrics["pr_auc"],
        "oof_precision_tuned": tuned_metrics["precision"],
        "oof_recall_tuned": tuned_metrics["recall"],
        "oof_f1_tuned": tuned_metrics["f1"],
        "oof_fpr_tuned": tuned_metrics["fpr"],
        "oof_fnr_tuned": tuned_metrics["fnr"],
        "oof_precision_thr05": default_metrics["precision"],
        "oof_recall_thr05": default_metrics["recall"],
        "oof_f1_thr05": default_metrics["f1"],
        "oof_roc_auc_thr05": default_metrics["roc_auc"],
        "oof_pr_auc_thr05": default_metrics["pr_auc"],
    }
    return best_pipe, float(chosen_t), oof_info, oof_prob


for name, model in models.items():
    print(f"  - {name}")
    best_pipe, t_star, oof_info, oof_prob = fit_oof_and_threshold(name, model)
    fitted_pipes[name] = best_pipe
    chosen_thresholds[name] = t_star
    oof_prob_outputs[name] = oof_prob

    row = {"model": name}
    row.update(oof_info)
    oof_summary_rows.append(row)

oof_summary = pd.DataFrame(oof_summary_rows).sort_values("oof_f1_tuned", ascending=False)
oof_summary.to_csv(OUT_MODELS / "cv_oof_summary_resit.csv", index=False)

with open(OUT_MODELS / "best_params_resit.json", "w", encoding="utf-8") as f:
    json.dump(best_params, f, indent=2)

best_model_name = str(oof_summary.iloc[0]["model"])
best_model_threshold = float(oof_summary.iloc[0]["threshold_tuned"])

print("\nOOF summary:")
print(oof_summary[["model", "threshold_tuned", "oof_roc_auc", "oof_pr_auc", "oof_precision_tuned", "oof_recall_tuned", "oof_f1_tuned"]])
print("Best model by tuned OOF F1:", best_model_name)
print("Best model threshold:", best_model_threshold)


# -----------------------------
# 6) TEST EVALUATION + SAVE ALL PROBABILITIES
# -----------------------------
test_rows = []
threshold_rows = []
pr_curve_rows = []
calibration_rows = []
calibration_summary_rows = []
all_probs_df = pd.DataFrame({
    "y_true": y_test.reset_index(drop=True).astype(int),
})

y_true_test = y_test.to_numpy()

plt.figure(figsize=(7, 5))

for name, pipe in fitted_pipes.items():
    prob_test = pipe.predict_proba(X_test)[:, 1]
    t_star = chosen_thresholds[name]

    all_probs_df[f"{name}_prob"] = prob_test
    all_probs_df[f"{name}_pred_tuned"] = (prob_test >= t_star).astype(int)
    all_probs_df[f"{name}_threshold"] = t_star

    # Default and tuned test metrics.
    for threshold_label, threshold in [("0.50", 0.50), ("tuned", t_star)]:
        m = metrics_from_probs(y_true_test, prob_test, float(threshold))
        test_rows.append({
            "model": name,
            "threshold_label": threshold_label,
            "threshold_used": float(threshold),
            **m,
        })

    # Threshold sweep for all models.
    for t in THRESHOLDS:
        m = metrics_from_probs(y_true_test, prob_test, float(t))
        threshold_rows.append({"model": name, "threshold": float(t), **m})

    # PR curve data.
    precision_arr, recall_arr, thresholds_arr = precision_recall_curve(y_true_test, prob_test)
    # thresholds length is len(precision)-1; keep NaN for final point.
    padded_thresholds = list(thresholds_arr) + [np.nan]
    for p, r, thr in zip(precision_arr, recall_arr, padded_thresholds):
        pr_curve_rows.append({
            "model": name,
            "precision": float(p),
            "recall": float(r),
            "threshold": float(thr) if pd.notna(thr) else np.nan,
        })
    plt.plot(recall_arr, precision_arr, label=f"{name} (PR-AUC={average_precision_score(y_true_test, prob_test):.3f})")

    # Calibration curve and Brier score.
    frac_pos, mean_pred = calibration_curve(y_true_test, prob_test, n_bins=10, strategy="quantile")
    for bin_idx, (mp, fp) in enumerate(zip(mean_pred, frac_pos), start=1):
        calibration_rows.append({
            "model": name,
            "bin": bin_idx,
            "mean_predicted_probability": float(mp),
            "fraction_of_positives": float(fp),
        })
    calibration_summary_rows.append({
        "model": name,
        "brier_score": float(brier_score_loss(y_true_test, prob_test)),
    })

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-recall curves on the held-out test set")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_FIGURES / "pr_curves_models_resit.png", dpi=300)
plt.close()

# Save calibration figure.
plt.figure(figsize=(6, 5))
plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
for name in fitted_pipes.keys():
    cdf = pd.DataFrame(calibration_rows)
    csub = cdf[cdf["model"] == name]
    plt.plot(csub["mean_predicted_probability"], csub["fraction_of_positives"], marker="o", label=name)
plt.xlabel("Mean predicted probability")
plt.ylabel("Fraction of positives")
plt.title("Calibration curves on the held-out test set")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_FIGURES / "calibration_curves_models_resit.png", dpi=300)
plt.close()

# Save test outputs.
test_df = pd.DataFrame(test_rows)
test_df.to_csv(OUT_MODELS / "test_results_resit.csv", index=False)

threshold_sweep_df = pd.DataFrame(threshold_rows)
threshold_sweep_df.to_csv(OUT_MODELS / "threshold_sweep_all_models_resit.csv", index=False)

pr_curve_df = pd.DataFrame(pr_curve_rows)
pr_curve_df.to_csv(OUT_MODELS / "pr_curve_data_resit.csv", index=False)

calibration_df = pd.DataFrame(calibration_rows)
calibration_df.to_csv(OUT_MODELS / "calibration_curve_data_resit.csv", index=False)

calibration_summary_df = pd.DataFrame(calibration_summary_rows)
calibration_summary_df.to_csv(OUT_MODELS / "calibration_summary_resit.csv", index=False)

all_probs_df.to_csv(OUT_MODELS / "test_probabilities_all_models_resit.csv", index=False)

# Model difference table for practical-significance discussion.
tuned_test = test_df[test_df["threshold_label"] == "tuned"].copy()
metric_cols_for_delta = ["roc_auc", "pr_auc", "precision", "recall", "f1", "fpr", "fnr", "brier_score"]
ref = tuned_test[tuned_test["model"] == best_model_name].iloc[0]
delta_rows = []
for _, row in tuned_test.iterrows():
    out = {"reference_best_model": best_model_name, "model": row["model"]}
    for metric in metric_cols_for_delta:
        out[f"delta_vs_best_{metric}"] = float(ref[metric] - row[metric])
    delta_rows.append(out)
pd.DataFrame(delta_rows).to_csv(OUT_MODELS / "model_performance_differences_vs_best_resit.csv", index=False)

print("\nTest results:")
print(tuned_test[["model", "threshold_used", "roc_auc", "pr_auc", "precision", "recall", "f1", "fpr", "fnr"]])


# -----------------------------
# 7) CONFUSION MATRICES FOR BEST MODEL
# -----------------------------
best_prob_test = all_probs_df[f"{best_model_name}_prob"].to_numpy()
best_pred_05 = (best_prob_test >= 0.50).astype(int)
best_pred_tuned = (best_prob_test >= best_model_threshold).astype(int)

pd.DataFrame(
    confusion_matrix(y_true_test, best_pred_05, labels=[0, 1]),
    index=["true_0", "true_1"],
    columns=["pred_0", "pred_1"],
).to_csv(OUT_MODELS / "confusion_matrix_best_model_threshold05_resit.csv")

pd.DataFrame(
    confusion_matrix(y_true_test, best_pred_tuned, labels=[0, 1]),
    index=["true_0", "true_1"],
    columns=["pred_0", "pred_1"],
).to_csv(OUT_MODELS / "confusion_matrix_best_model_tuned_resit.csv")


# -----------------------------
# 8) SUBGROUP METRICS FOR BEST MODEL WITH DISTRIBUTION CONTEXT
# -----------------------------
df_test = X_test.reset_index(drop=True).copy()
df_test[TARGET_COL] = y_test.reset_index(drop=True).astype(int)
df_test["y_prob"] = best_prob_test
df_test["y_pred"] = best_pred_tuned
df_test = make_group_labels(df_test)

subgroup_cols = [
    "SEX",
    "AGE_GROUP",
    "EDUCATION_GROUP",
    "INCOME_GROUP",
    "AGE_EDUCATION_GROUP",
    "SEX_INCOME_GROUP",
]

subgroup_df = subgroup_metrics_from_df(df_test, subgroup_cols=subgroup_cols)
subgroup_df.to_csv(OUT_SUBGROUPS / "subgroup_metrics_with_distribution_resit.csv", index=False)

individual_subgroups = ["SEX", "AGE_GROUP", "EDUCATION_GROUP", "INCOME_GROUP"]
combined_subgroups = ["AGE_EDUCATION_GROUP", "SEX_INCOME_GROUP"]
subgroup_df[subgroup_df["subgroup"].isin(individual_subgroups)].to_csv(
    OUT_SUBGROUPS / "individual_subgroup_metrics_with_distribution_resit.csv", index=False
)
subgroup_df[subgroup_df["subgroup"].isin(combined_subgroups)].to_csv(
    OUT_SUBGROUPS / "combined_subgroup_metrics_with_distribution_resit.csv", index=False
)

fairness_gap_df = make_fairness_gap_summary(subgroup_df)
fairness_gap_df.to_csv(OUT_SUBGROUPS / "fairness_gap_summary_extended_resit.csv", index=False)

# Save test-set subgroup distribution separately for methodology/results support.
distribution_cols = [
    "subgroup", "group", "support", "positive_cases", "negative_cases",
    "prevalence_diabetes", "predicted_positive_cases", "predicted_positive_rate"
]
subgroup_df[distribution_cols].to_csv(OUT_SUBGROUPS / "test_subgroup_distribution_resit.csv", index=False)

print("\nSubgroup outputs saved.")
print(subgroup_df[["subgroup", "group", "support", "positive_cases", "prevalence_diabetes", "precision", "recall", "fpr", "fnr"]])


# -----------------------------
# 9) FEATURE IMPORTANCE FOR SELECTED BEST MODEL
# -----------------------------
best_pipe = fitted_pipes[best_model_name]
fitted_preprocessor = best_pipe.named_steps["preprocess"]
fitted_model = best_pipe.named_steps["model"]
feature_names = fitted_preprocessor.get_feature_names_out()

importance_df = None
importance_method = None

if hasattr(fitted_model, "feature_importances_"):
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": fitted_model.feature_importances_,
    })
    importance_method = "feature_importances_"
elif hasattr(fitted_model, "coef_"):
    coefs = np.ravel(fitted_model.coef_)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": np.abs(coefs),
        "coefficient": coefs,
    })
    importance_method = "absolute_logistic_regression_coefficients"

if importance_df is not None:
    importance_df = importance_df.sort_values("importance", ascending=False)
    importance_df["importance_method"] = importance_method
    importance_df.to_csv(OUT_MODELS / "feature_importance_best_model_resit.csv", index=False)

    importance_df["original_variable"] = importance_df["feature"].apply(lambda x: map_back_to_original(str(x), categorical_features))
    grouped = (
        importance_df
        .groupby("original_variable", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    grouped["importance_method"] = importance_method
    grouped.to_csv(OUT_MODELS / "feature_importance_grouped_best_model_resit.csv", index=False)
else:
    pd.DataFrame([{
        "note": f"No feature importance method implemented for best model {best_model_name}."
    }]).to_csv(OUT_MODELS / "feature_importance_best_model_resit.csv", index=False)


# -----------------------------
# 10) RUN SUMMARY
# -----------------------------
summary_lines = []
summary_lines.append("RESIT MODELING RUN SUMMARY")
summary_lines.append("")
summary_lines.append("Target definition: self-reported diagnosed diabetes status from BRFSS, not clinically verified diabetes.")
summary_lines.append(f"Dataset: {DATA_FILE}")
summary_lines.append(f"Dataset shape: {df.shape}")
summary_lines.append(f"Target positives: {int(y.sum())}")
summary_lines.append(f"Target prevalence: {float(y.mean()):.6f}")
summary_lines.append(f"Train size: {X_train.shape}; Test size: {X_test.shape}")
summary_lines.append(f"CV: StratifiedKFold(n_splits={N_SPLITS_CV}, shuffle=True, random_state={RANDOM_STATE})")
summary_lines.append(f"RandomizedSearchCV n_iter: {N_ITER_SEARCH}")
summary_lines.append("")
summary_lines.append("Tuning objective: ROC-AUC, used as threshold-independent model-ranking objective during hyperparameter search.")
summary_lines.append("Threshold selection: F1-maximizing threshold selected from OOF training probabilities.")
summary_lines.append("Additional resit outputs: PR curves, expanded subgroup metrics, extended fairness-relevant gap summary, data-distribution context, calibration/Brier outputs.")
summary_lines.append("")
summary_lines.append(f"Best model by tuned OOF F1: {best_model_name}")
summary_lines.append(f"Selected threshold: {best_model_threshold}")
summary_lines.append("")
summary_lines.append("Key output files:")
for p in [
    OUT_MODELS / "cv_oof_summary_resit.csv",
    OUT_MODELS / "test_results_resit.csv",
    OUT_MODELS / "test_probabilities_all_models_resit.csv",
    OUT_MODELS / "pr_curve_data_resit.csv",
    OUT_FIGURES / "pr_curves_models_resit.png",
    OUT_SUBGROUPS / "subgroup_metrics_with_distribution_resit.csv",
    OUT_SUBGROUPS / "fairness_gap_summary_extended_resit.csv",
    OUT_SUBGROUPS / "test_subgroup_distribution_resit.csv",
    OUT_MODELS / "feature_importance_grouped_best_model_resit.csv",
]:
    summary_lines.append(f"- {p}")

(OUT_MODELS / "run_summary_resit.txt").write_text("\n".join(summary_lines), encoding="utf-8")

print("\nDone. Resit modeling outputs saved in:")
print("-", OUT_MODELS.resolve())
print("-", OUT_SUBGROUPS.resolve())
print("-", OUT_FIGURES.resolve())
