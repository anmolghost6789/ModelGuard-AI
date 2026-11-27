"""Label-free multi-signal instance telemetry extractor for tabular models.

Extracts 14 strictly label-free instance signals organized into:
  Pillar 1 - Data Quality (4):
      dq_missing_frac, dq_range_violation_frac, dq_max_abs_z, dq_mean_abs_z
  Pillar 2 - Distribution Shift Distance (4):
      shift_mahalanobis, shift_knn_dist, shift_iforest_anom, shift_rare_cat_frac
  Pillar 3 - Prediction & Epistemic Uncertainty (5):
      unc_max_prob, unc_entropy, unc_margin, unc_logit_abs, unc_ens_std
  Supporting Stability Indicator (1):
      stab_local_flip_rate

Every reference statistic (bounds, inverse covariance, k-NN index, IsolationForest,
categorical frequency table) is fit exclusively on the base training split.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors

PILLAR_GROUPS: Dict[str, List[str]] = {
    "Quality": [
        "dq_missing_frac",
        "dq_range_violation_frac",
        "dq_max_abs_z",
        "dq_mean_abs_z",
    ],
    "Shift": [
        "shift_mahalanobis",
        "shift_knn_dist",
        "shift_iforest_anom",
        "shift_rare_cat_frac",
    ],
    "Uncertainty": [
        "unc_max_prob",
        "unc_entropy",
        "unc_margin",
        "unc_logit_abs",
        "unc_ens_std",
    ],
    "Stability": [
        "stab_local_flip_rate",
    ],
}

TELEMETRY_FEATURES: List[str] = (
    PILLAR_GROUPS["Quality"]
    + PILLAR_GROUPS["Shift"]
    + PILLAR_GROUPS["Uncertainty"]
    + PILLAR_GROUPS["Stability"]
)

ABLATION_CONFIGS: Dict[str, List[str]] = {
    "Quality-Only": PILLAR_GROUPS["Quality"],
    "Shift-Only": PILLAR_GROUPS["Shift"],
    "Uncertainty-Only": PILLAR_GROUPS["Uncertainty"],
    "Quality+Shift": PILLAR_GROUPS["Quality"] + PILLAR_GROUPS["Shift"],
    "Uncertainty+Quality": PILLAR_GROUPS["Uncertainty"] + PILLAR_GROUPS["Quality"],
    "Uncertainty+Shift": PILLAR_GROUPS["Uncertainty"] + PILLAR_GROUPS["Shift"],
    "3-Pillars (No Stability)": (
        PILLAR_GROUPS["Quality"] + PILLAR_GROUPS["Shift"] + PILLAR_GROUPS["Uncertainty"]
    ),
    "Full Multi-Signal (Proposed)": TELEMETRY_FEATURES,
}


def compute_epistemic_std(
    base_model: Any,
    X_proc: np.ndarray,
    committee: Optional[List[Any]] = None,
) -> np.ndarray:
    """Compute prediction standard deviation across RF trees or bootstrap committee."""
    if committee:
        preds = np.column_stack([m.predict_proba(X_proc)[:, 1] for m in committee])
        return np.std(preds, axis=1)

    if hasattr(base_model, "estimators_") and len(base_model.estimators_) > 1:
        tree_preds = np.column_stack(
            [est.predict_proba(X_proc)[:, 1] for est in base_model.estimators_]
        )
        return np.std(tree_preds, axis=1)

    return np.zeros(X_proc.shape[0], dtype=np.float64)


class InstanceTelemetryExtractor:
    """Fit label-free reference distributions on train data and score test batches."""

    def __init__(
        self,
        num_cols: List[str],
        cat_cols: List[str],
        preprocessor: ColumnTransformer,
        n_knn_ref: int = 2000,
        n_neighbors: int = 5,
        n_perturbations: int = 16,
        perturb_sigma: float = 0.15,
        random_state: int = 42,
    ) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.feature_cols = self.num_cols + self.cat_cols
        self.preprocessor = preprocessor
        self.n_knn_ref = n_knn_ref
        self.n_neighbors = n_neighbors
        self.n_perturbations = n_perturbations
        self.perturb_sigma = perturb_sigma
        self.random_state = random_state

        self.num_min_: np.ndarray = np.array([])
        self.num_max_: np.ndarray = np.array([])
        self.num_mean_: np.ndarray = np.array([])
        self.num_std_: np.ndarray = np.array([])
        self.cov_inv_: np.ndarray = np.array([])
        self.z_mean_: np.ndarray = np.array([])
        self.knn_: Optional[NearestNeighbors] = None
        self.iforest_: Optional[IsolationForest] = None
        self.common_cats_: Dict[str, set] = {}

    def _transform_numeric(self, X_proc: np.ndarray) -> np.ndarray:
        """Extract standardized imputed numeric slice (always leading columns)."""
        return X_proc[:, : len(self.num_cols)]

    def fit(self, X_raw_train: pd.DataFrame) -> "InstanceTelemetryExtractor":
        """Fit quality bounds, covariance inverse, k-NN, IsolationForest, and category support."""
        raw_num = X_raw_train[self.num_cols].to_numpy(dtype=np.float64)
        self.num_min_ = np.nanmin(raw_num, axis=0)
        self.num_max_ = np.nanmax(raw_num, axis=0)
        self.num_mean_ = np.nanmean(raw_num, axis=0)
        raw_std = np.nanstd(raw_num, axis=0)
        self.num_std_ = np.where(raw_std > 1e-6, raw_std, 1.0)

        X_proc = self.preprocessor.transform(X_raw_train[self.feature_cols])
        Z = self._transform_numeric(X_proc)

        # Ridge-regularized covariance for stable Mahalanobis distances
        self.z_mean_ = np.mean(Z, axis=0)
        cov = np.cov(Z, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        reg = 1e-2 * np.eye(cov.shape[0])
        self.cov_inv_ = np.linalg.pinv(cov + reg)

        rng = np.random.default_rng(self.random_state)
        ref_n = min(self.n_knn_ref, Z.shape[0])
        ref_idx = rng.choice(Z.shape[0], size=ref_n, replace=False)

        self.knn_ = NearestNeighbors(n_neighbors=self.n_neighbors, algorithm="brute")
        self.knn_.fit(Z[ref_idx])

        self.iforest_ = IsolationForest(
            n_estimators=100,
            max_samples=min(1024, X_proc.shape[0]),
            contamination="auto",
            random_state=self.random_state,
            n_jobs=1,
        )
        self.iforest_.fit(X_proc)

        self.common_cats_ = {}
        for col in self.cat_cols:
            vals = X_raw_train[col].dropna().astype(str)
            freqs = vals.value_counts(normalize=True)
            self.common_cats_[col] = set(freqs[freqs >= 0.02].index.tolist())

        return self

    def _compute_quality_signals(self, X_raw: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Compute raw data quality indicators prior to imputation."""
        n = len(X_raw)
        dq_missing = X_raw[self.feature_cols].isna().mean(axis=1).to_numpy(dtype=np.float64)

        raw_num = X_raw[self.num_cols].to_numpy(dtype=np.float64)
        valid = ~np.isnan(raw_num)

        # Flag values strictly outside empirical training [min, max] with small tolerance for float noise
        tol = 1e-6 * np.maximum(1.0, np.abs(self.num_max_ - self.num_min_))
        out_of_range = valid & ((raw_num < self.num_min_ - tol) | (raw_num > self.num_max_ + tol))
        valid_counts = np.maximum(valid.sum(axis=1), 1)
        dq_range_viol = out_of_range.sum(axis=1) / valid_counts

        abs_z = np.where(valid, np.abs((raw_num - self.num_mean_) / self.num_std_), 0.0)
        abs_z = np.clip(abs_z, 0.0, 50.0)
        dq_max_z = np.max(abs_z, axis=1) if raw_num.shape[1] > 0 else np.zeros(n)
        dq_mean_z = (abs_z.sum(axis=1) / valid_counts) if raw_num.shape[1] > 0 else np.zeros(n)

        return {
            "dq_missing_frac": dq_missing,
            "dq_range_violation_frac": dq_range_viol,
            "dq_max_abs_z": dq_max_z,
            "dq_mean_abs_z": dq_mean_z,
        }

    def _compute_shift_signals(
        self, X_raw: pd.DataFrame, X_proc: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Compute feature-space distribution shift indicators."""
        n = len(X_raw)
        Z = self._transform_numeric(X_proc)
        d = max(1, Z.shape[1])

        diff = Z - self.z_mean_
        quad = np.einsum("ij,jk,ik->i", diff, self.cov_inv_, diff)
        mahal = np.sqrt(np.maximum(quad, 0.0) / d)
        shift_mahal = np.clip(mahal, 0.0, 50.0)

        assert self.knn_ is not None and self.iforest_ is not None
        dists, _ = self.knn_.kneighbors(Z, return_distance=True)
        shift_knn = np.clip(dists.mean(axis=1) / np.sqrt(d), 0.0, 50.0)

        shift_iforest = -self.iforest_.score_samples(X_proc)

        if self.cat_cols:
            rare_flags = []
            for col in self.cat_cols:
                vals = X_raw[col].astype(str)
                is_missing = X_raw[col].isna().to_numpy()
                is_uncommon = ~vals.isin(self.common_cats_[col]).to_numpy()
                rare_flags.append((is_missing | is_uncommon).astype(np.float64))
            shift_rare_cat = np.mean(np.column_stack(rare_flags), axis=1)
        else:
            shift_rare_cat = np.zeros(n, dtype=np.float64)

        return {
            "shift_mahalanobis": shift_mahal,
            "shift_knn_dist": shift_knn,
            "shift_iforest_anom": shift_iforest,
            "shift_rare_cat_frac": shift_rare_cat,
        }

    def _compute_uncertainty_and_stability(
        self,
        X_proc: np.ndarray,
        base_model: Any,
        committee: Optional[List[Any]],
        seed_offset: int,
    ) -> Dict[str, np.ndarray]:
        """Compute predictive uncertainty, epistemic spread, and perturbation flip rate."""
        n = X_proc.shape[0]
        probs = base_model.predict_proba(X_proc)[:, 1]
        p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
        base_pred = (probs >= 0.5).astype(np.int64)

        unc_max_prob = np.maximum(probs, 1.0 - probs)
        unc_entropy = -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))
        unc_margin = np.abs(2.0 * probs - 1.0)
        unc_logit_abs = np.clip(np.abs(np.log(p_clip / (1.0 - p_clip))), 0.0, 15.0)
        unc_ens_std = compute_epistemic_std(base_model, X_proc, committee=committee)

        # Vectorized chunked local perturbation flip rate in standardized numeric coordinates
        rng = np.random.default_rng(self.random_state + seed_offset)
        d_num = len(self.num_cols)
        flip_rate = np.zeros(n, dtype=np.float64)
        chunk_size = 4000
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            batch = X_proc[start:end]
            bs = end - start
            repeated = np.repeat(batch, self.n_perturbations, axis=0)
            noise = rng.normal(0.0, self.perturb_sigma, size=(bs * self.n_perturbations, d_num))
            repeated[:, :d_num] += noise
            pert_probs = base_model.predict_proba(repeated)[:, 1]
            pert_preds = (pert_probs >= 0.5).astype(np.int64).reshape(bs, self.n_perturbations)
            flip_rate[start:end] = np.mean(pert_preds != base_pred[start:end, None], axis=1)

        return {
            "unc_max_prob": unc_max_prob,
            "unc_entropy": unc_entropy,
            "unc_margin": unc_margin,
            "unc_logit_abs": unc_logit_abs,
            "unc_ens_std": unc_ens_std,
            "stab_local_flip_rate": flip_rate,
        }

    def extract_static(self, X_raw: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Compute model-independent quality + shift signals and encoded matrix."""
        X_proc = self.preprocessor.transform(X_raw[self.feature_cols])
        static_sigs: Dict[str, np.ndarray] = {}
        static_sigs.update(self._compute_quality_signals(X_raw))
        static_sigs.update(self._compute_shift_signals(X_raw, X_proc))
        return static_sigs, X_proc

    def extract_dynamic(
        self,
        static_sigs: Dict[str, np.ndarray],
        X_proc: np.ndarray,
        base_model: Any,
        committee: Optional[List[Any]] = None,
        seed_offset: int = 0,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Combine cached static signals with model uncertainty & perturbation flip rate."""
        sig_unc = self._compute_uncertainty_and_stability(
            X_proc, base_model, committee=committee, seed_offset=seed_offset
        )
        combined: Dict[str, np.ndarray] = dict(static_sigs)
        combined.update(sig_unc)
        telemetry_df = pd.DataFrame(combined)[TELEMETRY_FEATURES]
        base_pred = (base_model.predict_proba(X_proc)[:, 1] >= 0.5).astype(int)
        return telemetry_df, base_pred

    def transform(
        self,
        X_raw: pd.DataFrame,
        base_model: Any,
        committee: Optional[List[Any]] = None,
        seed_offset: int = 0,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Extract all 14 telemetry features and return (telemetry_df, base_pred)."""
        static_sigs, X_proc = self.extract_static(X_raw)
        return self.extract_dynamic(
            static_sigs, X_proc, base_model, committee=committee, seed_offset=seed_offset
        )
