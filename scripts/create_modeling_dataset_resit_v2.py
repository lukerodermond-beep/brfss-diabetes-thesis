"""
Create_modeling_dataset

"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

# =========================
# CONFIG
# =========================
DATA_FILE = Path("LLCP2023.XPT")
OLD_MODELING_DATASET = Path("modeling_dataset.csv")
OUT_DIR = Path("resit_outputs") / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "TARGET_BIN"
FINAL_VARS = [
    "TARGET_BIN",
    "AGE",
    "SEX",
    "EDUCATION",
    "INCOME",
    "SMOKING",
    "PHYS_ACTIVITY",
    "BMI_CAT",
    "HYPERTENSION",
    "CHOLESTEROL",
    "ALCOHOL_FREQ",
]

# =========================
# HELPERS
# =========================
def pct(x: float) -> float:
    return round(float(x) * 100, 3)


def prevalence(series: pd.Series) -> float:
    if len(series) == 0:
        return np.nan
    return float(series.astype(int).mean())


def bmi_category(bmi: float) -> str | float:
    if pd.isna(bmi):
        return np.nan
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal weight"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def recode_alcohol_resit(x: float) -> str | float:
    """Correct ALCDAY4 recoding based on BRFSS codebook.

    101-199 = days per week
    201-299 = days in past 30 days
    888 = No drinks in past 30 days (valid response)
    777 = Don't know / not sure (missing)
    999 = Refused (missing)
    """
    if pd.isna(x):
        return np.nan
    x = int(x)
    if x in [777, 999]:
        return np.nan
    if x == 888:
        return "No drinks in past 30 days"
    if 101 <= x <= 199:
        return "Days per week"
    if 201 <= x <= 299:
        return "Days in past 30 days"
    return np.nan


def summarize_distribution(df: pd.DataFrame, variable: str, target_col: str = TARGET_COL) -> pd.DataFrame:
    rows = []
    for category, sub in df.groupby(variable, dropna=False):
        n = len(sub)
        positives = int(sub[target_col].sum()) if target_col in sub else np.nan
        rows.append({
            "variable": variable,
            "category": "Missing" if pd.isna(category) else str(category),
            "n": n,
            "percent_of_sample": pct(n / len(df)) if len(df) else np.nan,
            "positive_cases": positives,
            "diabetes_prevalence_percent": pct(positives / n) if n and positives == positives else np.nan,
        })
    return pd.DataFrame(rows)


# =========================
# LOAD RAW DATA
# =========================
if not DATA_FILE.exists():
    raise FileNotFoundError(f"Could not find {DATA_FILE.resolve()}. Run from folder containing LLCP2023.XPT.")

print("Loading BRFSS XPT file. This can take a few minutes...")
df_raw = pd.read_sas(DATA_FILE, format="xport")
df_raw.columns = [str(c).upper() for c in df_raw.columns]
raw_n = len(df_raw)
print(f"Raw shape: {df_raw.shape}")

# Save raw ALCDAY4 counts for audit
if "ALCDAY4" in df_raw.columns:
    df_raw["ALCDAY4"].value_counts(dropna=False).rename_axis("ALCDAY4").reset_index(name="count").to_csv(
        OUT_DIR / "audit_raw_value_counts_ALCDAY4.csv", index=False
    )

# =========================
# TARGET RECODING
# =========================
df = df_raw.copy()
df["TARGET_BIN"] = df["DIABETE4"].replace({1: 1, 3: 0})
df["TARGET_BIN"] = df["TARGET_BIN"].where(df["TARGET_BIN"].isin([0, 1]))
valid_target_n = int(df["TARGET_BIN"].notna().sum())
df = df.dropna(subset=["TARGET_BIN"]).copy()
df["TARGET_BIN"] = df["TARGET_BIN"].astype(int)

# =========================
# PREDICTOR RECODING
# =========================
df["AGE"] = df["_AGE80"]
df["SEX"] = df["SEXVAR"].map({1: "Male", 2: "Female"})
df["EDUCATION"] = df["EDUCA"].replace({9: np.nan})
# EDUCA code 9 is a non-informative/refused response and is excluded for complete-case modeling.
df["INCOME"] = df["INCOME3"].replace({77: np.nan, 99: np.nan})
df["SMOKING"] = df["_SMOKER3"].replace({9: np.nan})
df["PHYS_ACTIVITY"] = df["_TOTINDA"].replace({9: np.nan})
df["BMI"] = df["_BMI5"].replace({9999: np.nan}) / 100
# If _BMI5 was missing/9999, BMI becomes nan. Keep as missing for complete-case model.
df["BMI_CAT"] = df["BMI"].apply(bmi_category)
df["HYPERTENSION"] = df["BPHIGH6"].replace({2: np.nan, 7: np.nan, 9: np.nan})
df["CHOLESTEROL"] = df["TOLDHI3"].replace({7: np.nan, 9: np.nan})
df["ALCOHOL_FREQ"] = df["ALCDAY4"].apply(recode_alcohol_resit)

# =========================
# AUDIT BEFORE COMPLETE-CASE FILTERING
# =========================
model_before_drop = df[FINAL_VARS].copy()
missing_summary = (
    model_before_drop.isna().sum().reset_index()
    .rename(columns={"index": "variable", 0: "missing_count"})
)
missing_summary["missing_percent_after_valid_target"] = (missing_summary["missing_count"] / len(model_before_drop) * 100).round(3)
missing_summary.to_csv(OUT_DIR / "missingness_selected_variables_before_dropna.csv", index=False)

# Distribution before drop for alcohol to verify correction
model_before_drop["ALCOHOL_FREQ"].value_counts(dropna=False).rename_axis("ALCOHOL_FREQ").reset_index(name="count").to_csv(
    OUT_DIR / "audit_recode_counts_ALCOHOL_FREQ_before_dropna.csv", index=False
)

# =========================
# COMPLETE-CASE MODELING DATASET
# =========================
model_df = model_before_drop.dropna().copy()
model_df.to_csv(OUT_DIR / "modeling_dataset_resit.csv", index=False)

# Also save in current folder if user wants to run existing scripts quickly after renaming paths
# model_df.to_csv("modeling_dataset_resit.csv", index=False)

# =========================
# OUTPUT: EXCLUSION FLOW
# =========================
exclusion_rows = [
    {"step": "Raw BRFSS 2023 respondents", "n_remaining": raw_n, "n_removed_step": 0},
    {"step": "Valid binary target: self-reported diagnosed diabetes vs no diabetes", "n_remaining": valid_target_n, "n_removed_step": raw_n - valid_target_n},
    {"step": "Complete cases on selected predictors", "n_remaining": len(model_df), "n_removed_step": valid_target_n - len(model_df)},
]

if OLD_MODELING_DATASET.exists():
    old = pd.read_csv(OLD_MODELING_DATASET)
    exclusion_rows.append({
        "step": "Submitted modeling dataset size (for comparison only)",
        "n_remaining": len(old),
        "n_removed_step": np.nan,
    })
    exclusion_rows.append({
        "step": "Difference: resit complete-case N minus submitted N",
        "n_remaining": len(model_df) - len(old),
        "n_removed_step": np.nan,
    })

pd.DataFrame(exclusion_rows).to_csv(OUT_DIR / "exclusion_flow_resit.csv", index=False)

# =========================
# OUTPUT: OVERALL SAMPLE DISTRIBUTION
# =========================
overall_rows = [
    {"metric": "Final complete-case N", "value": len(model_df)},
    {"metric": "Self-reported diagnosed diabetes positive cases", "value": int(model_df[TARGET_COL].sum())},
    {"metric": "No reported diabetes cases", "value": int((model_df[TARGET_COL] == 0).sum())},
    {"metric": "Self-reported diagnosed diabetes prevalence (%)", "value": pct(model_df[TARGET_COL].mean())},
]

if OLD_MODELING_DATASET.exists():
    old = pd.read_csv(OLD_MODELING_DATASET)
    overall_rows.extend([
        {"metric": "Submitted final N", "value": len(old)},
        {"metric": "Submitted positive cases", "value": int(old[TARGET_COL].sum())},
        {"metric": "Submitted diabetes prevalence (%)", "value": pct(old[TARGET_COL].mean())},
    ])

pd.DataFrame(overall_rows).to_csv(OUT_DIR / "sample_distribution_overall_resit.csv", index=False)

# =========================
# OUTPUT: DEMOGRAPHIC / PREDICTOR DISTRIBUTIONS
# =========================
distribution_vars = [
    "SEX", "AGE", "EDUCATION", "INCOME", "SMOKING", "PHYS_ACTIVITY",
    "BMI_CAT", "HYPERTENSION", "CHOLESTEROL", "ALCOHOL_FREQ"
]

# For AGE, also provide a thesis-style age group distribution
model_df["AGE_GROUP_50"] = np.where(model_df["AGE"] < 50, "Young (<50)", "Old (>=50)")

all_dist = []
for var in ["SEX", "AGE_GROUP_50", "EDUCATION", "INCOME", "SMOKING", "PHYS_ACTIVITY", "BMI_CAT", "HYPERTENSION", "CHOLESTEROL", "ALCOHOL_FREQ"]:
    all_dist.append(summarize_distribution(model_df, var))

pd.concat(all_dist, ignore_index=True).to_csv(OUT_DIR / "sample_distribution_by_variable_resit.csv", index=False)

# =========================
# PRINT SUMMARY
# =========================
print("\nSaved resit data outputs to:", OUT_DIR.resolve())
print("\nFinal resit modeling dataset shape:", model_df.shape)
print("Target counts:")
print(model_df[TARGET_COL].value_counts().to_string())
print("\nAlcohol categories after corrected recoding:")
print(model_df["ALCOHOL_FREQ"].value_counts(dropna=False).to_string())

if OLD_MODELING_DATASET.exists():
    print("\nSubmitted dataset comparison:")
    print(f"Submitted N: {len(old):,}")
    print(f"Resit N:     {len(model_df):,}")
    print(f"Difference:  {len(model_df) - len(old):,}")
