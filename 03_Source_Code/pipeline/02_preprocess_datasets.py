"""Preprocess raw tabular benchmarks into zero-leakage domain splits.

Produces four non-overlapping splits per dataset under data/processed/<name>/:
  - train.csv      : Base model training split
  - meta_train.csv : Disjoint meta-detector training split
  - test_clean.csv : Held-out in-distribution evaluation split
  - test_shift.csv : Natural temporal or demographic shift evaluation split

Raw missing values are preserved in the exported CSV splits so downstream
data-quality telemetry can inspect real missingness prior to imputation.
Fitted scikit-learn preprocessors and metadata are saved via joblib.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "01_Raw_Datasets"
PROCESSED_DIR = PROJECT_ROOT / "02_Processed_Datasets" / "instance_telemetry"


def load_adult_income() -> Tuple[pd.DataFrame, List[str], List[str], Dict[str, pd.DataFrame]]:
    """Load UCI Adult Income and partition into Private vs Non-Private domain shift."""
    cols = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education_num",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
        "native_country",
        "income",
    ]
    adult_dir = RAW_DIR / "adult_income"
    df_tr = pd.read_csv(
        adult_dir / "adult.data",
        header=None,
        names=cols,
        na_values="?",
        skipinitialspace=True,
    )
    df_te = pd.read_csv(
        adult_dir / "adult.test",
        header=None,
        names=cols,
        na_values="?",
        skipinitialspace=True,
        skiprows=1,
    )
    df = pd.concat([df_tr, df_te], ignore_index=True)
    df = df.dropna(subset=["income"]).reset_index(drop=True)
    df["target"] = (df["income"].astype(str).str.strip().str.rstrip(".") == ">50K").astype(int)

    num_cols = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    cat_cols = [
        "workclass",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native_country",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in cat_cols:
        df[col] = df[col].astype("object")

    df = df[num_cols + cat_cols + ["target"]].copy()
    is_private = df["workclass"].eq("Private")
    in_domain = df[is_private].reset_index(drop=True)
    test_shift = df[~is_private].reset_index(drop=True)

    train_df, rest_df = train_test_split(
        in_domain,
        train_size=0.55,
        stratify=in_domain["target"],
        random_state=RANDOM_STATE,
    )
    meta_train_df, test_clean_df = train_test_split(
        rest_df,
        train_size=0.45,
        stratify=rest_df["target"],
        random_state=RANDOM_STATE,
    )

    splits = {
        "train": train_df.reset_index(drop=True),
        "meta_train": meta_train_df.reset_index(drop=True),
        "test_clean": test_clean_df.reset_index(drop=True),
        "test_shift": test_shift.reset_index(drop=True),
    }
    return df, num_cols, cat_cols, splits


def load_beijing_pm25() -> Tuple[pd.DataFrame, List[str], List[str], Dict[str, pd.DataFrame]]:
    """Load UCI Beijing PM2.5 and partition chronologically by calendar year."""
    csv_path = RAW_DIR / "beijing_pm25" / "PRSA_data_2010.1.1-2014.12.31.csv"
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["pm2.5"]).reset_index(drop=True)

    # Strict training-split median prevents any future target threshold leakage.
    train_mask = df["year"] <= 2011
    train_median = float(df.loc[train_mask, "pm2.5"].median())
    df["target"] = (df["pm2.5"] >= train_median).astype(int)

    num_cols = ["month", "hour", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
    cat_cols = ["cbwd"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["cbwd"] = df["cbwd"].replace("cv", np.nan)  # "cv" denotes calm/variable missing direction

    keep_cols = num_cols + cat_cols + ["target"]
    splits = {
        "train": df.loc[df["year"] <= 2011, keep_cols].reset_index(drop=True),
        # Partition 2012 by half-month blocks so both meta_train and test_clean span all 4 seasons evenly
        "meta_train": df.loc[(df["year"] == 2012) & (df["day"] <= 15), keep_cols].reset_index(drop=True),
        "test_clean": df.loc[(df["year"] == 2012) & (df["day"] >= 16), keep_cols].reset_index(drop=True),
        "test_shift": df.loc[df["year"] >= 2013, keep_cols].reset_index(drop=True),
    }
    return df[keep_cols], num_cols, cat_cols, splits


def load_electricity_elec2() -> Tuple[pd.DataFrame, List[str], List[str], Dict[str, pd.DataFrame]]:
    """Load NSW Electricity ELEC2 and partition chronologically across interconnect drift."""
    csv_path = RAW_DIR / "electricity_elec2" / "electricity.csv"
    df = pd.read_csv(csv_path)
    df["target"] = (df["class"].astype(str).str.strip().str.upper() == "UP").astype(int)

    num_cols = ["period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
    cat_cols = ["day"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["day"] = df["day"].astype(str)

    df = df[num_cols + cat_cols + ["target"]].copy()
    # In ELEC2, interconnect telemetry (vicprice, vicdemand, transfer) activates at index 17424.
    # Keeping train/meta_train/test_clean before 17400 prevents shift leakage into clean test.
    splits = {
        "train": df.iloc[0:10000].reset_index(drop=True),
        "meta_train": df.iloc[10000:13700].reset_index(drop=True),
        "test_clean": df.iloc[13700:17400].reset_index(drop=True),
        "test_shift": df.iloc[17424:].reset_index(drop=True),
    }
    return df, num_cols, cat_cols, splits


def build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """Create training-only imputer, scaler, and one-hot encoder pipeline."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers: List[Tuple[str, Any, List[str]]] = [("num", num_pipe, num_cols)]
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=0.01,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def process_dataset(
    key: str,
    loader_fn: Any,
    shift_description: str,
) -> Dict[str, Any]:
    """Process one dataset, fit preprocessor on train split, and export artifacts."""
    df_all, num_cols, cat_cols, splits = loader_fn()
    out_dir = PROCESSED_DIR / key
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = num_cols + cat_cols
    X_train = splits["train"][feature_cols]
    preprocessor = build_preprocessor(num_cols, cat_cols)
    preprocessor.fit(X_train)

    for split_name, split_df in splits.items():
        split_df.to_csv(out_dir / f"{split_name}.csv", index=False)

    meta = {
        "dataset": key,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_cols": feature_cols,
        "shift_description": shift_description,
        "n_transformed_features": int(preprocessor.transform(X_train.iloc[:5]).shape[1]),
    }
    joblib.dump({"preprocessor": preprocessor, "metadata": meta}, out_dir / "preprocessor.joblib")
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    raw_missing = float(df_all[feature_cols].isna().mean().mean())
    row: Dict[str, Any] = {
        "dataset": key,
        "total_rows": int(len(df_all)),
        "num_features": len(num_cols),
        "cat_features": len(cat_cols),
        "transformed_dim": meta["n_transformed_features"],
        "raw_missing_cell_pct": round(raw_missing * 100.0, 2),
        "shift_definition": shift_description,
    }
    for split_name, split_df in splits.items():
        row[f"{split_name}_n"] = int(len(split_df))
        row[f"{split_name}_pos_rate"] = round(float(split_df["target"].mean()), 4)
    return row


def main() -> None:
    """Run preprocessing across all benchmark datasets."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    registry = [
        (
            "adult_income",
            load_adult_income,
            "Cohort shift: Private sector -> Non-Private & missing workclass",
        ),
        (
            "beijing_pm25",
            load_beijing_pm25,
            "Temporal shift: 2010-2012 -> 2013-2014 seasonal meteorological drift",
        ),
        (
            "electricity_elec2",
            load_electricity_elec2,
            "Concept drift: Pre-interconnect (0-17.4k) -> Active interconnect (17.4k+)",
        ),
    ]
    summary_rows = [process_dataset(key, fn, desc) for key, fn, desc in registry]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(PROCESSED_DIR / "dataset_summary.csv", index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
