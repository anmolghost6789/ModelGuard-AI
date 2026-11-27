# src/stress_engine.py
"""
Domain-Agnostic Controlled Perturbation Engine.

All perturbations modify raw input batches X_raw WITHOUT imputing missingness
beforehand, ensuring downstream observable quality monitors inspect authentic
corrupted inputs prior to the primary model's preprocessing pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class StressTestEngine:
    """Applies controlled quality and distribution perturbations to raw tabular batches."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

    def apply_missingness(
        self,
        X_raw: pd.DataFrame,
        cols: Optional[List[str]] = None,
        missing_rate: float = 0.15,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Injects MCAR missing values (NaN) directly into raw features without premature imputation."""
        X_out = X_raw.copy()
        target_cols = [c for c in (cols or list(X_out.columns)) if c in X_out.columns]
        n_rows = len(X_out)
        if not target_cols or n_rows == 0:
            return X_out, {"type": "missingness", "rate": 0.0, "corrupted_cells": 0}

        mask = self.rng.rand(n_rows, len(target_cols)) < missing_rate
        for idx, col in enumerate(target_cols):
            col_mask = mask[:, idx]
            if pd.api.types.is_integer_dtype(X_out[col]):
                X_out[col] = X_out[col].astype(float)
            X_out.loc[col_mask, col] = np.nan

        return X_out, {
            "type": "missingness",
            "rate": float(missing_rate),
            "corrupted_cells": int(mask.sum()),
        }

    def apply_gaussian_noise(
        self,
        X_raw: pd.DataFrame,
        numerical_cols: List[str],
        ref_stds: Optional[Dict[str, float]] = None,
        noise_scale: float = 0.5,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Injects zero-mean Gaussian sensor noise scaled by each feature's training std."""
        X_out = X_raw.copy()
        num_cols = [c for c in numerical_cols if c in X_out.columns]
        for col in num_cols:
            s = pd.to_numeric(X_out[col], errors="coerce")
            sd = (ref_stds or {}).get(col, float(s.std()) if s.std() > 0 else 1.0)
            noise = self.rng.normal(0.0, noise_scale * max(sd, 1e-6), size=len(X_out))
            X_out[col] = s + noise
        return X_out, {"type": "noise", "noise_scale": float(noise_scale)}

    def apply_outliers(
        self,
        X_raw: pd.DataFrame,
        numerical_cols: List[str],
        ref_stds: Optional[Dict[str, float]] = None,
        outlier_rate: float = 0.10,
        magnitude_std: float = 4.5,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Injects sudden extreme sensor spike outliers (+/- magnitude_std * training_std)."""
        X_out = X_raw.copy()
        num_cols = [c for c in numerical_cols if c in X_out.columns]
        n_rows = len(X_out)
        if not num_cols or n_rows == 0:
            return X_out, {"type": "outliers", "outlier_rate": 0.0}

        mask = self.rng.rand(n_rows, len(num_cols)) < outlier_rate
        for idx, col in enumerate(num_cols):
            col_mask = mask[:, idx]
            if not np.any(col_mask):
                continue
            s = pd.to_numeric(X_out[col], errors="coerce")
            sd = (ref_stds or {}).get(col, float(s.std()) if s.std() > 0 else 1.0)
            direction = self.rng.choice([-1.0, 1.0], size=int(col_mask.sum()))
            X_out[col] = s.astype(float)
            X_out.loc[col_mask, col] = X_out.loc[col_mask, col] + direction * magnitude_std * max(sd, 1e-6)

        return X_out, {"type": "outliers", "outlier_rate": float(outlier_rate), "magnitude_std": float(magnitude_std)}

    def apply_covariate_shift(
        self,
        X_raw: pd.DataFrame,
        numerical_cols: List[str],
        ref_stds: Optional[Dict[str, float]] = None,
        shift_stds: Optional[Dict[str, float]] = None,
        uniform_shift_std: Optional[float] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Applies systematic standardized covariate shift (in training std units) across numerical features."""
        X_out = X_raw.copy()
        num_cols = [c for c in numerical_cols if c in X_out.columns]
        if shift_stds is None:
            delta_map = {}
            for i, col in enumerate(num_cols):
                base_s = uniform_shift_std if uniform_shift_std is not None else 1.2
                sign = 1.0 if (i % 2 == 0) else -0.8
                delta_map[col] = base_s * sign
        else:
            delta_map = shift_stds

        for col, z_shift in delta_map.items():
            if col not in X_out.columns:
                continue
            s = pd.to_numeric(X_out[col], errors="coerce")
            sd = (ref_stds or {}).get(col, float(s.std()) if s.std() > 0 else 1.0)
            X_out[col] = s + z_shift * max(sd, 1e-6)

        return X_out, {"type": "covariate_shift", "shift_stds": delta_map}

    def apply_categorical_shift(
        self,
        X_raw: pd.DataFrame,
        categorical_cols: List[str],
        ref_rare_values: Optional[Dict[str, Any]] = None,
        inflation_rate: float = 0.35,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Shifts categorical distributions toward rare/minority categories observed in training."""
        X_out = X_raw.copy()
        cat_cols = [c for c in categorical_cols if c in X_out.columns]
        if not cat_cols or len(X_out) == 0:
            return X_out, {"type": "categorical_shift", "inflation_rate": 0.0}

        for col in cat_cols[:2]:
            vals = X_out[col].dropna()
            if len(vals) == 0:
                continue
            if ref_rare_values and col in ref_rare_values:
                target_val = ref_rare_values[col]
            else:
                vc = vals.value_counts()
                target_val = vc.index[-1]
            mask = self.rng.rand(len(X_out)) < inflation_rate
            X_out.loc[mask, col] = target_val

        return X_out, {"type": "categorical_shift", "inflation_rate": float(inflation_rate)}

    def apply_class_imbalance_shift(
        self,
        X_raw: pd.DataFrame,
        y: pd.Series,
        pos_ratio: float = 0.15,
    ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """Resamples batch instances to simulate severe target prior shift."""
        pos_idx = y[y == 1].index.to_numpy()
        neg_idx = y[y == 0].index.to_numpy()
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            return X_raw.copy(), y.copy(), {"type": "class_imbalance", "skipped": True}

        total_n = len(y)
        n_pos = max(1, int(total_n * pos_ratio))
        n_neg = max(1, total_n - n_pos)
        s_pos = self.rng.choice(pos_idx, size=n_pos, replace=True)
        s_neg = self.rng.choice(neg_idx, size=n_neg, replace=True)
        comb = np.concatenate([s_pos, s_neg])
        self.rng.shuffle(comb)
        return X_raw.loc[comb].reset_index(drop=True), y.loc[comb].reset_index(drop=True), {
            "type": "class_imbalance",
            "pos_ratio": float(pos_ratio),
        }

    def apply_compound_stress(
        self,
        X_raw: pd.DataFrame,
        numerical_cols: List[str],
        categorical_cols: List[str],
        ref_stds: Optional[Dict[str, float]] = None,
        ref_rare_values: Optional[Dict[str, Any]] = None,
        missing_rate: float = 0.15,
        noise_scale: float = 0.60,
        shift_std: float = 1.20,
        outlier_rate: float = 0.08,
        cat_inflation: float = 0.25,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Applies combined covariate drift, noise, outliers, categorical shift, and missingness."""
        X1, _ = self.apply_covariate_shift(X_raw, numerical_cols, ref_stds=ref_stds, uniform_shift_std=shift_std)
        X2, _ = self.apply_gaussian_noise(X1, numerical_cols, ref_stds=ref_stds, noise_scale=noise_scale)
        X3, _ = self.apply_outliers(X2, numerical_cols, ref_stds=ref_stds, outlier_rate=outlier_rate)
        X4, _ = self.apply_categorical_shift(X3, categorical_cols, ref_rare_values=ref_rare_values, inflation_rate=cat_inflation)
        X5, _ = self.apply_missingness(X4, cols=numerical_cols + categorical_cols, missing_rate=missing_rate)
        return X5, {"type": "compound"}
