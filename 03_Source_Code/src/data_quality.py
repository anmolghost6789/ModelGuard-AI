# src/data_quality.py
"""
Data Quality Analyzer & Observable Reference-Aware Batch Quality Telemetry.

Computes standalone quality reports (DataQualityAnalyzer) and strictly
label-free, zero-oracle batch quality telemetry directly on raw incoming
batches prior to imputation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class ReferenceQualityStats:
    """Reference statistics computed strictly on the training partition."""

    numerical_cols: List[str]
    categorical_cols: List[str]
    num_means: Dict[str, float]
    num_stds: Dict[str, float]
    num_vars: Dict[str, float]
    num_mins: Dict[str, float]
    num_maxs: Dict[str, float]
    num_iqr_bounds: Dict[str, tuple]
    corr_matrix: np.ndarray


def fit_reference_quality_stats(
    X_train_raw: pd.DataFrame,
    numerical_cols: List[str],
    categorical_cols: List[str],
) -> ReferenceQualityStats:
    """Computes training reference quality baselines with zero test leakage."""
    num_cols = [c for c in numerical_cols if c in X_train_raw.columns]
    cat_cols = [c for c in categorical_cols if c in X_train_raw.columns]

    num_means, num_stds, num_vars, num_mins, num_maxs, num_iqr = {}, {}, {}, {}, {}, {}
    for col in num_cols:
        s = pd.to_numeric(X_train_raw[col], errors="coerce").dropna()
        if len(s) == 0:
            num_means[col], num_stds[col], num_vars[col] = 0.0, 1.0, 1.0
            num_mins[col], num_maxs[col] = 0.0, 0.0
            num_iqr[col] = (0.0, 0.0)
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = max(q3 - q1, 1e-6)
        std_val = float(s.std())
        num_means[col] = float(s.mean())
        num_stds[col] = std_val if std_val > 1e-6 else 1e-3
        num_vars[col] = max(float(s.var()), 1e-6)
        num_mins[col] = float(s.min())
        num_maxs[col] = float(s.max())
        num_iqr[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    if len(num_cols) >= 2:
        corr_df = X_train_raw[num_cols].apply(pd.to_numeric, errors="coerce").fillna(num_means).corr().fillna(0.0)
        corr_mat = corr_df.to_numpy(dtype=float)
    else:
        corr_mat = np.eye(max(1, len(num_cols)), dtype=float)

    return ReferenceQualityStats(
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        num_means=num_means,
        num_stds=num_stds,
        num_vars=num_vars,
        num_mins=num_mins,
        num_maxs=num_maxs,
        num_iqr_bounds=num_iqr,
        corr_matrix=corr_mat,
    )


def compute_observable_batch_quality(
    X_batch_raw: pd.DataFrame,
    ref_stats: ReferenceQualityStats,
) -> Dict[str, float]:
    """
    Measures 6 strictly observable, zero-oracle data quality indicators directly
    from a raw incoming batch X_batch_raw prior to model imputation.
    """
    n_rows = len(X_batch_raw)
    if n_rows == 0:
        return {
            "obs_missing_rate": 0.0,
            "obs_outlier_rate": 0.0,
            "obs_range_violation_rate": 0.0,
            "obs_variance_log_ratio": 0.0,
            "obs_correlation_shift": 0.0,
            "obs_data_quality_score": 1.0,
        }

    all_cols = [c for c in (ref_stats.numerical_cols + ref_stats.categorical_cols) if c in X_batch_raw.columns]
    if not all_cols:
        all_cols = list(X_batch_raw.columns)

    # 1. Observed missingness across all input cells (NaN or '?' markers)
    batch_chk = X_batch_raw[all_cols].replace({"?": np.nan, "nan": np.nan, "None": np.nan})
    obs_missing_rate = float(batch_chk.isnull().mean().mean())

    # 2. Observed duplicate rate
    obs_duplicate_rate = float(batch_chk.duplicated().mean())

    # 3. Numerical outliers (>3.5 training stds), out-of-range violations, variance ratio
    outlier_rates: List[float] = []
    range_violations: List[float] = []
    var_log_ratios: List[float] = []

    num_cols = [c for c in ref_stats.numerical_cols if c in X_batch_raw.columns]
    for col in num_cols:
        s = pd.to_numeric(X_batch_raw[col], errors="coerce").dropna()
        if len(s) == 0:
            outlier_rates.append(0.0)
            range_violations.append(0.0)
            var_log_ratios.append(3.0)
            continue

        mu_tr = ref_stats.num_means[col]
        sd_tr = ref_stats.num_stds[col]
        z_out = ((s - mu_tr).abs() > (3.5 * sd_tr)).mean()
        outlier_rates.append(float(z_out))

        lo, hi = ref_stats.num_mins[col], ref_stats.num_maxs[col]
        span = max(hi - lo, 1e-6)
        r_viol = ((s < lo - 0.02 * span) | (s > hi + 0.02 * span)).mean()
        range_violations.append(float(r_viol))

        var_b = max(float(s.var()) if len(s) > 1 else 0.0, 1e-6)
        var_tr = max(ref_stats.num_vars[col], 1e-6)
        var_log_ratios.append(float(min(4.0, abs(np.log(var_b / var_tr)))))

    obs_outlier_rate = float(np.mean(outlier_rates)) if outlier_rates else 0.0
    obs_range_violation_rate = float(np.mean(range_violations)) if range_violations else 0.0
    obs_variance_log_ratio = float(np.mean(var_log_ratios)) if var_log_ratios else 0.0

    # 4. Feature correlation matrix divergence (captures noise/missingness correlation breakdown)
    if len(num_cols) >= 2:
        b_num = X_batch_raw[num_cols].apply(pd.to_numeric, errors="coerce").fillna(ref_stats.num_means)
        corr_b = b_num.corr().fillna(0.0).to_numpy(dtype=float)
        obs_correlation_shift = float(np.linalg.norm(corr_b - ref_stats.corr_matrix, ord="fro") / len(num_cols))
    else:
        obs_correlation_shift = 0.0

    # 5. Composite observable Data Quality Score in [0, 1]
    penalty = (
        1.5 * obs_missing_rate
        + 1.8 * obs_outlier_rate
        + 1.5 * obs_range_violation_rate
        + 0.15 * obs_variance_log_ratio
        + 0.35 * obs_correlation_shift
        + 0.5 * obs_duplicate_rate
    )
    obs_dqs = float(np.clip(1.0 - penalty, 0.0, 1.0))

    return {
        "obs_missing_rate": obs_missing_rate,
        "obs_outlier_rate": obs_outlier_rate,
        "obs_range_violation_rate": obs_range_violation_rate,
        "obs_variance_log_ratio": obs_variance_log_ratio,
        "obs_correlation_shift": obs_correlation_shift,
        "obs_data_quality_score": obs_dqs,
    }


class DataQualityAnalyzer:
    """Comprehensive standalone data quality auditor for tabular datasets."""

    def __init__(self, df: pd.DataFrame, target_col: Optional[str] = None, task_type: str = "classification"):
        self.df = df.copy()
        self.target_col = target_col
        self.task_type = task_type
        self.n_rows, self.n_cols = df.shape
        self.feature_cols = [c for c in df.columns if c != target_col]

    def compute_completeness(self) -> Dict[str, Any]:
        missing_per_col = self.df.isnull().sum()
        total_missing = int(missing_per_col.sum())
        total_cells = self.n_rows * self.n_cols
        missing_rate_overall = total_missing / (total_cells + 1e-9)
        col_missing_pct = (missing_per_col / (self.n_rows + 1e-9) * 100).to_dict()
        severely_missing_cols = [c for c, p in col_missing_pct.items() if p > 20.0]
        score = max(0.0, 100.0 * (1.0 - missing_rate_overall * 2.0))
        return {
            "score": float(score),
            "total_missing_cells": total_missing,
            "overall_missing_pct": float(missing_rate_overall * 100),
            "col_missing_pct": col_missing_pct,
            "severely_missing_cols": severely_missing_cols,
        }

    def compute_uniqueness(self) -> Dict[str, Any]:
        n_duplicates = int(self.df.duplicated().sum())
        duplicate_rate = n_duplicates / (self.n_rows + 1e-9)
        score = max(0.0, 100.0 * (1.0 - duplicate_rate * 3.0))
        return {
            "score": float(score),
            "duplicate_rows": n_duplicates,
            "duplicate_pct": float(duplicate_rate * 100),
        }

    def compute_plausibility_and_outliers(self) -> Dict[str, Any]:
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        numeric_feature_cols = [c for c in numeric_cols if c != self.target_col]
        outlier_counts = {}
        total_outlier_cells = 0
        total_num_cells = len(numeric_feature_cols) * self.n_rows

        for col in numeric_feature_cols:
            s = self.df[col].dropna()
            if len(s) == 0:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            cnt = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            outlier_counts[col] = cnt
            total_outlier_cells += cnt

        outlier_rate = total_outlier_cells / (total_num_cells + 1e-9)
        score = max(0.0, 100.0 * (1.0 - outlier_rate * 2.5))
        return {
            "score": float(score),
            "total_outlier_cells": int(total_outlier_cells),
            "overall_outlier_pct": float(outlier_rate * 100),
            "outlier_per_col": outlier_counts,
        }

    def compute_variance_health(self) -> Dict[str, Any]:
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        numeric_feature_cols = [c for c in numeric_cols if c != self.target_col]
        zero_var_cols, low_var_cols, variances = [], [], {}
        for col in numeric_feature_cols:
            v = float(self.df[col].var())
            variances[col] = v
            if v == 0.0 or np.isnan(v):
                zero_var_cols.append(col)
            elif v < 1e-4:
                low_var_cols.append(col)
        penalty = (len(zero_var_cols) * 25.0) + (len(low_var_cols) * 10.0)
        return {
            "score": float(max(0.0, 100.0 - penalty)),
            "zero_variance_cols": zero_var_cols,
            "low_variance_cols": low_var_cols,
            "variances": variances,
        }

    def compute_class_balance(self) -> Dict[str, Any]:
        if self.target_col is None or self.target_col not in self.df.columns:
            return {"score": 100.0, "status": "no_target_specified"}
        target_series = self.df[self.target_col].dropna()
        if self.task_type == "classification":
            counts = target_series.value_counts(normalize=True).values
            num_classes = len(counts)
            if num_classes <= 1:
                return {"score": 0.0, "status": "single_class_collapse"}
            norm_entropy = -np.sum(counts * np.log(counts + 1e-12)) / np.log(num_classes)
            return {
                "score": float(np.clip(norm_entropy * 100.0, 0.0, 100.0)),
                "class_ratios": self.df[self.target_col].value_counts(normalize=True).to_dict(),
                "normalized_entropy": float(norm_entropy),
            }
        skewness = float(abs(target_series.skew()))
        return {"score": float(max(0.0, 100.0 - min(100.0, skewness * 20.0))), "skewness": skewness}

    def generate_quality_report(self, weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        w = weights or {"completeness": 0.30, "plausibility": 0.25, "uniqueness": 0.15, "variance": 0.15, "balance": 0.15}
        comp = self.compute_completeness()
        uniq = self.compute_uniqueness()
        plaus = self.compute_plausibility_and_outliers()
        var_h = self.compute_variance_health()
        bal = self.compute_class_balance()

        overall_dqs = float(
            np.clip(
                w["completeness"] * comp["score"]
                + w["plausibility"] * plaus["score"]
                + w["uniqueness"] * uniq["score"]
                + w["variance"] * var_h["score"]
                + w["balance"] * bal["score"],
                0.0,
                100.0,
            )
        )
        warnings = []
        if comp["overall_missing_pct"] > 5.0:
            warnings.append(f"Missingness detected: {comp['overall_missing_pct']:.1f}% cells missing.")
        if uniq["duplicate_pct"] > 0.0:
            warnings.append(f"Duplicate rows detected: {uniq['duplicate_rows']} ({uniq['duplicate_pct']:.2f}%).")
        if plaus["overall_outlier_pct"] > 5.0:
            warnings.append(f"Elevated outlier density: {plaus['overall_outlier_pct']:.1f}% values outside 1.5x IQR.")
        if var_h["zero_variance_cols"]:
            warnings.append(f"Zero-variance features found: {var_h['zero_variance_cols']}.")
        if bal["score"] < 60.0:
            warnings.append("Severe target imbalance detected.")

        return {
            "data_quality_score": overall_dqs,
            "grade": "EXCELLENT" if overall_dqs >= 85 else ("ACCEPTABLE" if overall_dqs >= 70 else "POOR"),
            "component_scores": {
                "completeness": comp["score"],
                "plausibility": plaus["score"],
                "uniqueness": uniq["score"],
                "variance": var_h["score"],
                "class_balance": bal["score"],
            },
            "completeness_metrics": comp,
            "uniqueness_metrics": uniq,
            "plausibility_metrics": plaus,
            "variance_metrics": var_h,
            "balance_metrics": bal,
            "warnings": warnings,
        }
