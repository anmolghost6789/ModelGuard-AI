# src/drift_detector.py
"""Distribution Shift Detection Engine (KS, PSI, JSD, and Normalized Wasserstein-1)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

NUMERICAL_COLS = ["temp", "atemp", "hum", "windspeed"]
CATEGORICAL_COLS = ["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]


def calculate_psi(expected: np.ndarray, actual: np.ndarray, num_bins: int = 10, epsilon: float = 1e-4) -> float:
    """Computes Population Stability Index (PSI) using quantile bins defined on expected (train)."""
    expected = np.asarray(expected, dtype=float).ravel()
    actual = np.asarray(actual, dtype=float).ravel()
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(np.unique(expected)) <= 1 or len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, num_bins + 1)
    try:
        bin_edges = np.percentile(expected, quantiles)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 3:
            return 0.0
    except Exception:
        return 0.0

    exp_counts, _ = np.histogram(expected, bins=bin_edges)
    act_counts, _ = np.histogram(actual, bins=bin_edges)

    exp_pct = np.clip(exp_counts / len(expected), epsilon, 1.0)
    act_pct = np.clip(act_counts / len(actual), epsilon, 1.0)
    exp_pct /= np.sum(exp_pct)
    act_pct /= np.sum(act_pct)

    psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(max(0.0, psi_val))


def calculate_js_divergence(p_series: pd.Series, q_series: pd.Series) -> float:
    """Computes Jensen-Shannon divergence (base 2, bounded in [0, 1]) between categorical series."""
    p_str = p_series.fillna("MISSING").astype(str)
    q_str = q_series.fillna("MISSING").astype(str)
    all_categories = sorted(set(p_str.unique()).union(set(q_str.unique())))
    if not all_categories:
        return 0.0

    p_counts = p_str.value_counts(normalize=True).reindex(all_categories, fill_value=0.0).values
    q_counts = q_str.value_counts(normalize=True).reindex(all_categories, fill_value=0.0).values

    eps = 1e-6
    p_counts = (p_counts + eps) / (p_counts + eps).sum()
    q_counts = (q_counts + eps) / (q_counts + eps).sum()

    js_dist = jensenshannon(p_counts, q_counts, base=2)
    return float(np.clip(js_dist ** 2, 0.0, 1.0))


class DistributionShiftDetector:
    """Measures multi-metric distribution shift between training reference and evaluation batches."""

    def __init__(
        self,
        reference_df: pd.DataFrame,
        numerical_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
        max_ref_rows: int = 5000,
    ):
        if len(reference_df) > max_ref_rows:
            step = max(1, len(reference_df) // max_ref_rows)
            self.ref_df = reference_df.iloc[::step].head(max_ref_rows).copy()
        else:
            self.ref_df = reference_df.copy()
        self.numerical_cols = numerical_cols if numerical_cols is not None else [c for c in NUMERICAL_COLS if c in reference_df.columns]
        self.categorical_cols = categorical_cols if categorical_cols is not None else [c for c in CATEGORICAL_COLS if c in reference_df.columns]

        # Pre-cache clean reference arrays and bin edges for fast repeated batch evaluation
        self._num_cache: Dict[str, Dict[str, Any]] = {}
        for col in self.numerical_cols:
            if col not in self.ref_df.columns:
                continue
            vals = pd.to_numeric(self.ref_df[col], errors="coerce").dropna().to_numpy(dtype=float)
            edges = None
            exp_pct = None
            if len(np.unique(vals)) > 1:
                try:
                    e = np.percentile(vals, np.linspace(0, 100, 11))
                    e[0], e[-1] = -np.inf, np.inf
                    e = np.unique(e)
                    if len(e) >= 3:
                        edges = e
                        cnts, _ = np.histogram(vals, bins=edges)
                        ep = np.clip(cnts / len(vals), 1e-4, 1.0)
                        exp_pct = ep / np.sum(ep)
                except Exception:
                    pass
            self._num_cache[col] = {
                "vals": vals,
                "std": float(np.std(vals)) if len(vals) > 0 else 1.0,
                "edges": edges,
                "exp_pct": exp_pct,
            }

        self._cat_cache: Dict[str, Dict[str, float]] = {}
        for col in self.categorical_cols:
            if col not in self.ref_df.columns:
                continue
            s = self.ref_df[col].fillna("MISSING").astype(str)
            self._cat_cache[col] = s.value_counts(normalize=True).to_dict()

    def compute_feature_drift(self, eval_df: pd.DataFrame, alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
        drift_results: Dict[str, Dict[str, Any]] = {}

        for col in self.numerical_cols:
            if col not in eval_df.columns or col not in self._num_cache:
                continue
            cache = self._num_cache[col]
            ref_vals = cache["vals"]
            eval_vals = pd.to_numeric(eval_df[col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(ref_vals) == 0 or len(eval_vals) == 0:
                drift_results[col] = {
                    "type": "numerical",
                    "ks_stat": 1.0,
                    "ks_pvalue": 0.0,
                    "psi": 5.0,
                    "wasserstein_norm": 5.0,
                    "primary_score": 5.0,
                    "severity": "High",
                    "risk_level": "High",
                    "drift_detected": True,
                }
                continue

            ks_res = ks_2samp(ref_vals, eval_vals)
            if cache["edges"] is not None and cache["exp_pct"] is not None:
                act_cnts, _ = np.histogram(eval_vals, bins=cache["edges"])
                act_pct = np.clip(act_cnts / len(eval_vals), 1e-4, 1.0)
                act_pct = act_pct / np.sum(act_pct)
                exp_pct = cache["exp_pct"]
                psi_val = float(max(0.0, np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))))
            else:
                psi_val = 0.0
            ref_std = cache["std"]
            w_norm = float(wasserstein_distance(ref_vals, eval_vals) / max(ref_std, 1e-6))

            severity = "Low"
            if psi_val >= 0.25 or ks_res.statistic >= 0.30:
                severity = "High"
            elif psi_val >= 0.10 or ks_res.statistic >= 0.15:
                severity = "Medium"

            drift_results[col] = {
                "type": "numerical",
                "ks_stat": float(ks_res.statistic),
                "ks_pvalue": float(ks_res.pvalue),
                "psi": float(psi_val),
                "wasserstein_norm": float(min(10.0, w_norm)),
                "primary_score": float(psi_val),
                "severity": severity,
                "risk_level": severity,
                "drift_detected": bool(ks_res.pvalue < alpha or psi_val >= 0.10),
            }

        for col in self.categorical_cols:
            if col not in eval_df.columns:
                continue
            ref_s = self.ref_df[col].fillna("MISSING").astype(str)
            eval_s = eval_df[col].fillna("MISSING").astype(str)

            jsd = calculate_js_divergence(ref_s, eval_s)
            ref_vc = ref_s.value_counts(normalize=True).to_dict()
            eval_vc = eval_s.value_counts(normalize=True).to_dict()
            all_cats = set(ref_vc.keys()).union(set(eval_vc.keys()))

            eps = 1e-4
            cat_psi = sum((eval_vc.get(c, eps) - ref_vc.get(c, eps)) * np.log(eval_vc.get(c, eps) / ref_vc.get(c, eps)) for c in all_cats)
            cat_psi = float(max(0.0, cat_psi))

            severity = "Low"
            if cat_psi >= 0.25 or jsd >= 0.15:
                severity = "High"
            elif cat_psi >= 0.10 or jsd >= 0.05:
                severity = "Medium"

            drift_results[col] = {
                "type": "categorical",
                "js_divergence": float(jsd),
                "psi": float(cat_psi),
                "primary_score": float(cat_psi),
                "severity": severity,
                "risk_level": severity,
                "drift_detected": bool(jsd > 0.05 or cat_psi >= 0.10),
            }

        return drift_results

    def get_feature_drift_table(self, eval_df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
        drift_dict = self.compute_feature_drift(eval_df, alpha=alpha)
        rows = []
        for feat, d in drift_dict.items():
            metric_name = "PSI, KS & W1" if d["type"] == "numerical" else "PSI & JSD"
            rows.append({
                "Feature": feat,
                "Type": d["type"].capitalize(),
                "Metric": metric_name,
                "Shift Score (PSI)": f"{d['psi']:.4f}",
                "Shift Severity": d["severity"],
                "Risk Level": d["risk_level"],
            })
        return pd.DataFrame(rows)

    def compute_overall_drift(self, eval_df: pd.DataFrame, alpha: float = 0.05) -> Dict[str, Any]:
        f_drift = self.compute_feature_drift(eval_df, alpha=alpha)
        ks_stats = [v["ks_stat"] for v in f_drift.values() if "ks_stat" in v]
        psis = [v["psi"] for v in f_drift.values() if "psi" in v]
        jsds = [v["js_divergence"] for v in f_drift.values() if "js_divergence" in v]
        w_norms = [v["wasserstein_norm"] for v in f_drift.values() if "wasserstein_norm" in v]
        drifted_count = sum(1 for v in f_drift.values() if v.get("drift_detected", False))

        return {
            "mean_ks_stat": float(np.mean(ks_stats)) if ks_stats else 0.0,
            "max_ks_stat": float(np.max(ks_stats)) if ks_stats else 0.0,
            "mean_psi": float(np.mean(psis)) if psis else 0.0,
            "max_psi": float(np.max(psis)) if psis else 0.0,
            "mean_js_divergence": float(np.mean(jsds)) if jsds else 0.0,
            "mean_wasserstein_norm": float(np.mean(w_norms)) if w_norms else 0.0,
            "pct_features_shifted": float(drifted_count / (len(f_drift) + 1e-9)),
            "num_features_shifted": float(drifted_count),
            "feature_drift_dict": f_drift,
        }
