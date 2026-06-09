
"""
01_data_cleaning_and_knn_imputation.py

Purpose
-------
Clean the PISA data, handle item-level missing values using KNN imputation,
construct the focal variables, and export an analysis-ready dataset.

Notes
-----
- The raw PISA data are publicly available from the OECD PISA 2022 database and
  are not redistributed with this repository.
- The default input path assumes that the user has placed the dataset at
  data/1.csv. A .sav file can also be used if pyreadstat is installed.
- The creative family environment is constructed from CPFE4-CPFE6.
- KNN imputation is performed at the item level before composite scores are
  calculated.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer


# ---------------------------------------------------------------------
# 0. User settings
# ---------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA_PATH = PROJECT_DIR / "data" / "1.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

KNN_NEIGHBORS = 5
SPECIAL_MISSING_CODES = [95, 97, 99]
LIKERT_MIN = 1
LIKERT_MAX = 4

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# 1. Helper functions
# ---------------------------------------------------------------------

def read_data(path: Path) -> pd.DataFrame:
    """Read a CSV or SPSS file."""
    if not path.exists():
        alternative_sav = PROJECT_DIR / "pisa" / "environment" / "1.sav"
        if alternative_sav.exists():
            path = alternative_sav
        else:
            raise FileNotFoundError(
                f"Data file not found: {path}\n"
                "Place the public PISA file at data/1.csv, or update DATA_PATH."
            )

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, na_values=["", " ", "NA", "NaN"])
    if suffix == ".sav":
        try:
            return pd.read_spss(path)
        except ImportError as exc:
            raise ImportError(
                "Reading .sav files requires pyreadstat. Install it with: "
                "pip install pyreadstat"
            ) from exc
    raise ValueError("Unsupported file type. Please use .csv or .sav.")


def standardize_gender_name(df: pd.DataFrame) -> pd.DataFrame:
    """Rename a lower-case gender variable to GENDER if needed."""
    df = df.copy()
    if "GENDER" not in df.columns and "gender" in df.columns:
        df = df.rename(columns={"gender": "GENDER"})
    return df


def require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Stop with an informative message if required columns are missing."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError("The following required columns are missing: " + ", ".join(missing))


def recode_special_missing(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Convert focal columns to numeric and recode special missing codes as NaN."""
    df = df.copy()
    columns = list(columns)
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[columns] = df[columns].replace(SPECIAL_MISSING_CODES, np.nan)
    return df


def clip_likert(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Treat values outside the valid Likert range as missing."""
    df = df.copy()
    columns = list(columns)
    for col in columns:
        df.loc[(df[col] < LIKERT_MIN) | (df[col] > LIKERT_MAX), col] = np.nan
    return df


def cronbach_alpha(frame: pd.DataFrame) -> float:
    """Compute Cronbach's alpha using complete item covariance."""
    data = frame.dropna()
    if data.shape[0] < 2 or data.shape[1] < 2:
        return np.nan
    item_vars = data.var(axis=0, ddof=1)
    total_var = data.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    k = data.shape[1]
    return float((k / (k - 1)) * (1 - item_vars.sum() / total_var))


def create_growth_mindset_items(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Create 1-4 reverse-coded growth mindset items.

    Priority:
    1. If GM1R-GM4R exist and are already within 1-4, use them.
    2. Otherwise, reverse-code GM1-GM4 as 5 - GM.
    """
    df = df.copy()
    gm_r_items = [f"GM{i}R" for i in range(1, 5)]
    gm_raw_items = [f"GM{i}" for i in range(1, 5)]

    if all(col in df.columns for col in gm_r_items):
        for col in gm_r_items:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace(SPECIAL_MISSING_CODES, np.nan)
        observed = pd.concat([df[col].dropna() for col in gm_r_items])
        if not observed.empty and observed.between(LIKERT_MIN, LIKERT_MAX).all():
            return df, gm_r_items

    require_columns(df, gm_raw_items)
    for raw in gm_raw_items:
        df[raw] = pd.to_numeric(df[raw], errors="coerce").replace(SPECIAL_MISSING_CODES, np.nan)
        df.loc[(df[raw] < LIKERT_MIN) | (df[raw] > LIKERT_MAX), raw] = np.nan

    gm_cc_items = [f"GM{i}R_cc" for i in range(1, 5)]
    for i, raw in enumerate(gm_raw_items, start=1):
        df[f"GM{i}R_cc"] = 5 - df[raw]

    return df, gm_cc_items


# ---------------------------------------------------------------------
# 2. Load data and define variables
# ---------------------------------------------------------------------

df_raw = read_data(DATA_PATH)
df_raw = standardize_gender_name(df_raw)

cfe_items = [f"CPFE{i}" for i in range(4, 7)]       # Family items only
cse_items = [f"CSCE{i}" for i in range(1, 7)]
cseff_items = [f"CREA{i}" for i in range(1, 11)]
mloe_items = [f"MLOE{i}" for i in range(1, 7)]
floe_items = [f"FLOE{i}" for i in range(1, 7)]

df, gm_items = create_growth_mindset_items(df_raw)

focal_items = cfe_items + cse_items + gm_items + cseff_items
optional_covariate_items = [col for col in (mloe_items + floe_items + ["GENDER"]) if col in df.columns]

require_columns(df, focal_items)
df = recode_special_missing(df, focal_items + optional_covariate_items)
df = clip_likert(df, focal_items)


# ---------------------------------------------------------------------
# 3. Missingness summary before KNN
# ---------------------------------------------------------------------

missing_summary = (
    df[focal_items + optional_covariate_items]
    .isna()
    .sum()
    .rename("missing_n")
    .reset_index()
    .rename(columns={"index": "variable"})
)
missing_summary["missing_percent"] = missing_summary["missing_n"] / len(df)
missing_summary.to_csv(OUTPUT_DIR / "missing_summary_before_knn.csv", index=False)


# ---------------------------------------------------------------------
# 4. KNN imputation at the item level
# ---------------------------------------------------------------------

imputer = KNNImputer(n_neighbors=KNN_NEIGHBORS, weights="distance")
imputed_array = imputer.fit_transform(df[focal_items])
df_imputed = df.copy()
df_imputed[focal_items] = imputed_array

# Preserve the original 1-4 Likert response format.
for col in focal_items:
    df_imputed[col] = df_imputed[col].round().clip(LIKERT_MIN, LIKERT_MAX)


# ---------------------------------------------------------------------
# 5. Construct composite variables
# ---------------------------------------------------------------------

df_imputed["CFE"] = df_imputed[cfe_items].mean(axis=1)
df_imputed["CSE"] = df_imputed[cse_items].mean(axis=1)
df_imputed["GM"] = df_imputed[gm_items].mean(axis=1)
df_imputed["CSEff"] = df_imputed[cseff_items].mean(axis=1)

# Backward-compatible score names for users who prefer the old naming.
df_imputed["CPFE_score"] = df_imputed["CFE"]
df_imputed["CSCE_score"] = df_imputed["CSE"]
df_imputed["GM_score"] = df_imputed["GM"]
df_imputed["CREA_score"] = df_imputed["CSEff"]

# Parental education covariates, if available.
if "MLOE_SCO" not in df_imputed.columns and all(col in df_imputed.columns for col in mloe_items):
    for col in mloe_items:
        df_imputed.loc[(df_imputed[col] < 1) | (df_imputed[col] > 2), col] = np.nan
    df_imputed["MLOE_SCO"] = df_imputed[mloe_items].mean(axis=1, skipna=True)

if "FLOE_SCO" not in df_imputed.columns and all(col in df_imputed.columns for col in floe_items):
    for col in floe_items:
        df_imputed.loc[(df_imputed[col] < 1) | (df_imputed[col] > 2), col] = np.nan
    df_imputed["FLOE_SCO"] = df_imputed[floe_items].mean(axis=1, skipna=True)

if "GENDER" in df_imputed.columns:
    # Common PISA coding: 1 = female, 2 = male. This variable is kept only as a
    # convenience covariate. Check the codebook before using it in new analyses.
    df_imputed["gender_female1_male0"] = np.where(df_imputed["GENDER"] == 1, 1,
                                                  np.where(df_imputed["GENDER"] == 2, 0, np.nan))


# ---------------------------------------------------------------------
# 6. Reliability, descriptives, and correlations
# ---------------------------------------------------------------------

alpha_results = pd.DataFrame({
    "scale": ["CFE", "CSE", "GM", "CSEff"],
    "cronbach_alpha": [
        cronbach_alpha(df_imputed[cfe_items]),
        cronbach_alpha(df_imputed[cse_items]),
        cronbach_alpha(df_imputed[gm_items]),
        cronbach_alpha(df_imputed[cseff_items]),
    ],
})
alpha_results.to_csv(OUTPUT_DIR / "reliability_alpha.csv", index=False)

analysis_vars = ["CFE", "CSE", "GM", "CSEff"]
descriptives = df_imputed[analysis_vars].agg(["count", "mean", "std", "min", "max"]).T
descriptives.to_csv(OUTPUT_DIR / "descriptive_statistics_knn.csv")

correlations = df_imputed[analysis_vars].corr()
correlations.to_csv(OUTPUT_DIR / "correlation_matrix_knn.csv")


# ---------------------------------------------------------------------
# 7. Export analysis-ready data
# ---------------------------------------------------------------------

keep_cols = (
    ["CNT", "GENDER", "gender_female1_male0"] +
    focal_items +
    ["CFE", "CSE", "GM", "CSEff", "CPFE_score", "CSCE_score", "GM_score", "CREA_score"] +
    [col for col in ["MLOE_SCO", "FLOE_SCO"] if col in df_imputed.columns]
)
keep_cols = [col for col in keep_cols if col in df_imputed.columns]

df_imputed[focal_items].to_csv(OUTPUT_DIR / "knn_imputed_item_data.csv", index=False)
df_imputed[keep_cols].to_csv(OUTPUT_DIR / "analysis_dataset_knn.csv", index=False)

print("KNN data cleaning and variable construction finished.")
print(f"Raw N: {len(df_raw)}")
print(f"Output directory: {OUTPUT_DIR}")
print("Main analysis dataset: outputs/analysis_dataset_knn.csv")
