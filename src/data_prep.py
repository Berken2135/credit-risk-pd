"""Load, check and clean the UCI credit card default data.

The functions here are small on purpose so they are easy to read and reuse
in the notebook.
"""

from __future__ import annotations

import pandas as pd

# Columns that describe a client (used to train the models).
FEATURE_COLS = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]
TARGET_COL = "default"


def load_data(path: str) -> pd.DataFrame:
    """Read the clean CSV built from the UCI file."""
    return pd.read_csv(path)


def data_quality_report(df: pd.DataFrame) -> dict:
    """Return a few simple data checks: shape, missing values, duplicates,
    class balance and the raw category counts for EDUCATION and MARRIAGE."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "default_rate": float(df[TARGET_COL].mean()),
        "education_counts": df["EDUCATION"].value_counts().sort_index().to_dict(),
        "marriage_counts": df["MARRIAGE"].value_counts().sort_index().to_dict(),
    }


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the odd category codes and drop exact duplicate rows.

    EDUCATION: the data sheet documents 1=graduate school, 2=university,
    3=high school, 4=others. The data also has 0, 5 and 6, which are not
    documented. We fold them into 4 ("others").

    MARRIAGE: documented as 1=married, 2=single, 3=others. The data also has
    0, which is not documented, so we fold it into 3 ("others").
    """
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Add readable credit-limit and age bands for the EDA charts."""
    df = df.copy()
    df["limit_band"] = pd.cut(
        df["LIMIT_BAL"],
        bins=[0, 50_000, 100_000, 200_000, 350_000, float("inf")],
        labels=["0-50k", "50-100k", "100-200k", "200-350k", "350k+"],
    )
    df["age_band"] = pd.cut(
        df["AGE"],
        bins=[20, 29, 39, 49, 59, float("inf")],
        labels=["21-29", "30-39", "40-49", "50-59", "60+"],
    )
    return df
