"""Unified data ingestion, cleaning, leakage auditing, and chronological/domain splitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT_DIR / "01_Raw_Datasets"
PROCESSED_DIR = ROOT_DIR / "02_Processed_Datasets" / "batch_monitoring"


@dataclass
class PreparedDataset:
    """Container for a cleaned, split, leakage-audited dataset ready for experiments."""

    key: str
    display_name: str
    domain: str
    feature_cols: List[str]
    numerical_cols: List[str]
    categorical_cols: List[str]
    encoded_feature_names: List[str]
    splits: Dict[str, Dict[str, Any]]
    audit_report: Dict[str, Any]
    preprocessor: "TabPreprocessor"


class TabPreprocessor:
    """Fits imputers, encoders, and scalers strictly on training data."""

    def __init__(self, numerical_cols: List[str], categorical_cols: List[str]):
        self.numerical_cols = list(numerical_cols)
        self.categorical_cols = list(categorical_cols)
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")
        self.num_scaler = StandardScaler()
        self.cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.output_columns: List[str] = []
        self.is_fitted = False

    def fit(self, X_train: pd.DataFrame) -> "TabPreprocessor":
        if self.numerical_cols:
            num_vals = self.num_imputer.fit_transform(X_train[self.numerical_cols])
            self.num_scaler.fit(num_vals)
        if self.categorical_cols:
            cat_raw = X_train[self.categorical_cols].astype(str).replace({"nan": np.nan, "None": np.nan})
            cat_imp = self.cat_imputer.fit_transform(cat_raw)
            self.cat_encoder.fit(cat_imp)
            cat_names = list(self.cat_encoder.get_feature_names_out(self.categorical_cols))
        else:
            cat_names = []
        self.output_columns = list(self.numerical_cols) + cat_names
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("TabPreprocessor must be fitted on training data before transform.")
        parts = []
        if self.numerical_cols:
            num_vals = self.num_imputer.transform(X[self.numerical_cols])
            num_sc = self.num_scaler.transform(num_vals)
            parts.append(pd.DataFrame(num_sc, columns=self.numerical_cols, index=X.index))
        if self.categorical_cols:
            cat_raw = X[self.categorical_cols].astype(str).replace({"nan": np.nan, "None": np.nan})
            cat_imp = self.cat_imputer.transform(cat_raw)
            cat_enc = self.cat_encoder.transform(cat_imp)
            cat_names = list(self.cat_encoder.get_feature_names_out(self.categorical_cols))
            parts.append(pd.DataFrame(cat_enc, columns=cat_names, index=X.index))
        return pd.concat(parts, axis=1)


def _summarize_cleaning(raw_df: pd.DataFrame, clean_df: pd.DataFrame, dropped_cols: List[str], notes: List[str]) -> Dict[str, Any]:
    return {
        "raw_rows": int(len(raw_df)),
        "raw_cols": int(raw_df.shape[1]),
        "raw_missing_cells": int(raw_df.isnull().sum().sum()),
        "raw_duplicate_rows": int(raw_df.duplicated().sum()),
        "clean_rows": int(len(clean_df)),
        "clean_cols": int(clean_df.shape[1]),
        "clean_missing_cells": int(clean_df.isnull().sum().sum()),
        "clean_duplicate_rows": int(clean_df.duplicated().sum()),
        "dropped_leakage_or_id_cols": dropped_cols,
        "cleaning_notes": notes,
    }


def load_bike_sharing() -> PreparedDataset:
    raw_path = DATASETS_DIR / "bike_sharing" / "hour.csv"
    if not raw_path.exists():
        raw_path = ROOT_DIR / "hour.csv"
    raw_df = pd.read_csv(raw_path)
    df = raw_df.copy()
    df["dteday"] = pd.to_datetime(df["dteday"])
    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)

    numerical_cols = ["temp", "atemp", "hum", "windspeed"]
    categorical_cols = ["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
    feature_cols = categorical_cols + numerical_cols
    dropped_cols = ["instant", "casual", "registered", "yr"]

    train_mask = df["dteday"] <= "2011-12-31"
    val_mask = (df["dteday"] >= "2012-01-01") & (df["dteday"] <= "2012-03-31")
    test_mask = (df["dteday"] >= "2012-04-01") & (df["dteday"] <= "2012-06-30")
    fut_mask = df["dteday"] >= "2012-07-01"

    thresh = float(df.loc[train_mask, "cnt"].median())
    df["target"] = (df["cnt"] >= thresh).astype(int)

    audit = _summarize_cleaning(
        raw_df,
        df[feature_cols + ["target"]],
        dropped_cols,
        [
            "Removed arithmetic leakage columns casual + registered (exact sum = cnt).",
            "Removed sequential index 'instant' and year flag 'yr' to prevent timeline memorization.",
            f"Defined binary high-demand target using strictly 2011 training median cnt >= {thresh:.1f}.",
        ],
    )
    return _finalize_dataset(
        key="bike_sharing",
        display_name="UCI Bike Sharing (Mobility)",
        domain="Urban Mobility Telemetry",
        df=df,
        masks={"train": train_mask, "val": val_mask, "test": test_mask, "future": fut_mask},
        feature_cols=feature_cols,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        target_col="target",
        window_size=168,
        split_labels={
            "train": "2011-01 to 2011-12",
            "val": "Q1 2012",
            "test": "Q2 2012",
            "future": "H2 2012 (26 weekly batches)",
        },
        audit=audit,
    )


def load_beijing_pm25() -> PreparedDataset:
    raw_path = DATASETS_DIR / "beijing_pm25" / "PRSA_data_2010.1.1-2014.12.31.csv"
    raw_df = pd.read_csv(raw_path)
    df = raw_df.copy()
    # Record genuine natural missingness prior to target filtering
    n_missing_target = int(df["pm2.5"].isnull().sum())
    df = df.dropna(subset=["pm2.5"]).sort_values(["year", "month", "day", "hour"]).reset_index(drop=True)

    numerical_cols = ["DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
    categorical_cols = ["month", "day", "hour", "cbwd"]
    feature_cols = categorical_cols + numerical_cols
    dropped_cols = ["No", "year"]

    train_mask = df["year"] <= 2011
    val_mask = df["year"] == 2012
    # Split 2012 cleanly into Val (H1 2012) and Clean Test (H2 2012), Future = 2013-2014 (2 full years!)
    val_mask = (df["year"] == 2012) & (df["month"] <= 6)
    test_mask = (df["year"] == 2012) & (df["month"] >= 7)
    fut_mask = df["year"] >= 2013

    thresh = float(df.loc[train_mask, "pm2.5"].median())
    df["target"] = (df["pm2.5"] >= thresh).astype(int)

    audit = _summarize_cleaning(
        raw_df,
        df[feature_cols + ["target"]],
        dropped_cols,
        [
            f"Removed {n_missing_target} rows with naturally missing target sensor reading (pm2.5 = NaN).",
            "Removed row counter 'No' and calendar 'year' to avoid timeline leakage.",
            f"Defined hazardous air quality target using 2010-2011 training median pm2.5 >= {thresh:.1f} ug/m3.",
        ],
    )
    return _finalize_dataset(
        key="beijing_pm25",
        display_name="UCI Beijing PM2.5 (IoT Sensors)",
        domain="Environmental Sensor Telemetry",
        df=df,
        masks={"train": train_mask, "val": val_mask, "test": test_mask, "future": fut_mask},
        feature_cols=feature_cols,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        target_col="target",
        window_size=336,
        split_labels={
            "train": "2010-2011",
            "val": "H1 2012",
            "test": "H2 2012",
            "future": "2013-2014 (51 biweekly batches)",
        },
        audit=audit,
    )


def load_electricity_elec2() -> PreparedDataset:
    raw_path = DATASETS_DIR / "electricity_elec2" / "electricity.csv"
    raw_df = pd.read_csv(raw_path)
    df = raw_df.copy()
    df["target"] = (df["class"].astype(str).str.upper() == "UP").astype(int)

    numerical_cols = ["period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
    categorical_cols = ["day"]
    feature_cols = categorical_cols + numerical_cols
    dropped_cols = ["date", "class"]

    # Chronological partitions on 45,312 30-min intervals
    n = len(df)
    idx = np.arange(n)
    train_mask = idx < 12000
    val_mask = (idx >= 12000) & (idx < 15000)
    test_mask = (idx >= 15000) & (idx < 18000)
    fut_mask = idx >= 18000

    audit = _summarize_cleaning(
        raw_df,
        df[feature_cols + ["target"]],
        dropped_cols,
        [
            "Removed normalized 'date' timestamp column to prevent temporal index memorization.",
            "Preserved natural market interconnect regime transition in vicprice/transfer for authentic shift evaluation.",
        ],
    )
    return _finalize_dataset(
        key="electricity_elec2",
        display_name="NSW Electricity ELEC2 (Grid)",
        domain="Energy Grid Concept Drift",
        df=df,
        masks={"train": train_mask, "val": val_mask, "test": test_mask, "future": fut_mask},
        feature_cols=feature_cols,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        target_col="target",
        window_size=336,
        split_labels={
            "train": "Intervals 0-11,999",
            "val": "Intervals 12,000-14,999",
            "test": "Intervals 15,000-17,999",
            "future": "Intervals 18,000-45,311 (81 weekly batches)",
        },
        audit=audit,
    )


def load_adult_income() -> PreparedDataset:
    cols = [
        "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
        "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
        "hours_per_week", "native_country", "income",
    ]
    tr_raw = pd.read_csv(DATASETS_DIR / "adult_income" / "adult.data", names=cols, skipinitialspace=True, na_values="?")
    te_raw = pd.read_csv(DATASETS_DIR / "adult_income" / "adult.test", names=cols, skipinitialspace=True, skiprows=1, na_values="?")
    raw_df = pd.concat([tr_raw, te_raw], ignore_index=True)

    df = raw_df.copy()
    df["target"] = (df["income"].astype(str).str.strip().str.rstrip(".") == ">50K").astype(int)

    # Deduplicate exact records cleanly only on train or document natural duplicates
    numerical_cols = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    categorical_cols = ["workclass", "marital_status", "occupation", "relationship", "race", "sex"]
    feature_cols = categorical_cols + numerical_cols
    dropped_cols = ["fnlwgt", "education", "native_country", "income"]

    # Domain-shift split: Train/Val/CleanTest on Private sector; Shifted Future on Non-Private & Missing workclass!
    is_private = df["workclass"] == "Private"
    priv_idx = np.where(is_private)[0]
    non_priv_idx = np.where(~is_private)[0]

    train_mask = np.zeros(len(df), dtype=bool)
    val_mask = np.zeros(len(df), dtype=bool)
    test_mask = np.zeros(len(df), dtype=bool)
    fut_mask = np.zeros(len(df), dtype=bool)

    train_mask[priv_idx[:20000]] = True
    val_mask[priv_idx[20000:26953]] = True
    test_mask[priv_idx[26953:]] = True
    # Order shifted partition by workclass subgroup so sequential batches expose distinct domain shifts!
    shifted_order = df.iloc[non_priv_idx].sort_values(["workclass", "age"], na_position="last").index.to_numpy()
    fut_mask[shifted_order] = True

    # Reorder future slice cleanly later inside _finalize_dataset
    audit = _summarize_cleaning(
        raw_df,
        df[feature_cols + ["target"]],
        dropped_cols,
        [
            "Converted '?' sentinel strings into explicit NaN values to expose genuine natural missingness (workclass, occupation).",
            "Dropped census sampling weight 'fnlwgt' (non-causal survey weight) and redundant text column 'education' (captured by education_num).",
            "Evaluates real demographic domain shift: trained on Private sector, evaluated on Government, Self-Employed, and Missing-Workclass cohorts.",
        ],
    )
    return _finalize_dataset(
        key="adult_income",
        display_name="UCI Adult Census (Tabular)",
        domain="Socio-Economic Tabular Data",
        df=df,
        masks={"train": train_mask, "val": val_mask, "test": test_mask, "future": fut_mask},
        feature_cols=feature_cols,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        target_col="target",
        window_size=300,
        split_labels={
            "train": "Private Sector (20,000)",
            "val": "Private Holdout Val (6,953)",
            "test": "Private Clean Test (6,953)",
            "future": "Non-Private & Missing Cohorts (14,936)",
        },
        audit=audit,
        sort_future_by=["workclass", "age"],
    )


def _finalize_dataset(
    key: str,
    display_name: str,
    domain: str,
    df: pd.DataFrame,
    masks: Dict[str, Any],
    feature_cols: List[str],
    numerical_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    window_size: int,
    split_labels: Dict[str, str],
    audit: Dict[str, Any],
    sort_future_by: Optional[List[str]] = None,
) -> PreparedDataset:
    prep = TabPreprocessor(numerical_cols=numerical_cols, categorical_cols=categorical_cols)
    X_train_raw = df.loc[masks["train"], feature_cols].reset_index(drop=True)
    prep.fit(X_train_raw)

    splits: Dict[str, Dict[str, Any]] = {}
    for sname, mask in masks.items():
        sub = df.loc[mask].copy()
        if sname == "future" and sort_future_by:
            sub = sub.sort_values(sort_future_by, na_position="last")
        sub = sub.reset_index(drop=True)
        X_raw = sub[feature_cols].copy()
        X_proc = prep.transform(X_raw)
        y = sub[target_col].astype(int).reset_index(drop=True)
        splits[sname] = {
            "X_raw": X_raw,
            "X_proc": X_proc,
            "y": y,
            "label": split_labels[sname],
            "rows": int(len(sub)),
            "pos_rate": float(y.mean()),
            "raw_missing_rate": float(X_raw.isnull().mean().mean()),
        }

    audit["window_size"] = window_size
    audit["splits"] = {
        k: {"rows": v["rows"], "pos_rate": v["pos_rate"], "raw_missing_rate": v["raw_missing_rate"], "label": v["label"]}
        for k, v in splits.items()
    }

    return PreparedDataset(
        key=key,
        display_name=display_name,
        domain=domain,
        feature_cols=feature_cols,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        encoded_feature_names=prep.output_columns,
        splits=splits,
        audit_report=audit,
        preprocessor=prep,
    )


DATASET_LOADERS = {
    "bike_sharing": load_bike_sharing,
    "beijing_pm25": load_beijing_pm25,
    "electricity_elec2": load_electricity_elec2,
    "adult_income": load_adult_income,
}


def load_all_datasets(save_processed: bool = True) -> Dict[str, PreparedDataset]:
    """Loads, cleans, splits, and optionally exports all datasets to 02_Processed_Datasets/batch_monitoring/."""
    loaded: Dict[str, PreparedDataset] = {}
    summary_rows = []
    if save_processed:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for key, loader_fn in DATASET_LOADERS.items():
        ds = loader_fn()
        loaded[key] = ds
        if save_processed:
            out_dir = PROCESSED_DIR / key
            out_dir.mkdir(parents=True, exist_ok=True)
            for sname, sdict in ds.splits.items():
                df_out = sdict["X_raw"].copy()
                df_out["target"] = sdict["y"].values
                df_out.to_csv(out_dir / f"{sname}_clean.csv", index=False)
            (out_dir / "data_audit_report.json").write_text(json.dumps(ds.audit_report, indent=2), encoding="utf-8")

        summary_rows.append({
            "Dataset": ds.display_name,
            "Domain": ds.domain,
            "Total Clean Rows": sum(v["rows"] for v in ds.splits.values()),
            "Features (Num/Cat)": f"{len(ds.numerical_cols)} / {len(ds.categorical_cols)}",
            "Train Rows": ds.splits["train"]["rows"],
            "Val Rows": ds.splits["val"]["rows"],
            "Test Rows": ds.splits["test"]["rows"],
            "Future Rows": ds.splits["future"]["rows"],
            "Natural Missing Cells (Raw)": ds.audit_report["raw_missing_cells"],
        })

    if save_processed:
        pd.DataFrame(summary_rows).to_csv(PROCESSED_DIR / "all_datasets_summary.csv", index=False)

    return loaded
