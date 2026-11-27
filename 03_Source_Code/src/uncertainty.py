# src/uncertainty.py
"""Prediction Uncertainty Quantification, Calibration (ECE), and Epistemic Disagreement."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def compute_instance_uncertainty(
    probs: np.ndarray,
    model: Optional[Any] = None,
    X: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Computes per-instance confidence, normalized Shannon entropy, margin, and ensemble disagreement."""
    probs = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0 - 1e-12)

    if probs.ndim == 1 or probs.shape[1] == 1:
        p1 = probs.ravel()
        probs_2d = np.column_stack([1.0 - p1, p1])
    else:
        probs_2d = probs

    conf = np.max(probs_2d, axis=1)
    num_classes = probs_2d.shape[1]
    norm_factor = np.log(num_classes) if num_classes > 1 else 1.0
    entropy = np.clip(-np.sum(probs_2d * np.log(probs_2d), axis=1) / norm_factor, 0.0, 1.0)

    sorted_probs = np.sort(probs_2d, axis=1)
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]

    df_res = pd.DataFrame({
        "confidence": conf,
        "entropy": entropy,
        "margin": margin,
    })

    if model is not None and hasattr(model, "estimators_") and X is not None:
        try:
            X_arr = np.ascontiguousarray(X.values if hasattr(X, "values") else np.asarray(X), dtype=np.float32)
            ests = np.asarray(model.estimators_).ravel()
            if hasattr(ests[0], "predict_proba"):
                try:
                    tree_preds = np.array([t.predict_proba(X_arr, check_input=False)[:, 1] for t in ests])
                except TypeError:
                    tree_preds = np.array([t.predict_proba(X_arr)[:, 1] for t in ests])
                df_res["ensemble_variance"] = np.var(tree_preds, axis=0)
            else:
                df_res["ensemble_variance"] = 0.0
        except Exception:
            df_res["ensemble_variance"] = 0.0
    else:
        df_res["ensemble_variance"] = 0.0

    return df_res


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, pd.DataFrame]:
    """Computes Expected Calibration Error (ECE) and reliability binning statistics."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.clip(np.digitize(y_prob, bin_edges) - 1, 0, n_bins - 1)

    bin_data = []
    total_samples = max(1, len(y_true))
    ece = 0.0

    for i in range(n_bins):
        mask = bin_indices == i
        count = int(np.sum(mask))
        center = float((bin_edges[i] + bin_edges[i + 1]) / 2)
        if count > 0:
            avg_conf = float(np.mean(y_prob[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (count / total_samples) * abs(avg_acc - avg_conf)
            bin_data.append({
                "bin": i,
                "bin_center": center,
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
                "gap": abs(avg_acc - avg_conf),
            })
        else:
            bin_data.append({
                "bin": i,
                "bin_center": center,
                "count": 0,
                "avg_confidence": center,
                "avg_accuracy": 0.0,
                "gap": 0.0,
            })

    return float(ece), pd.DataFrame(bin_data)


def compute_batch_uncertainty_summary(
    probs: np.ndarray,
    model: Optional[Any] = None,
    X: Optional[pd.DataFrame] = None,
    val_mean_confidence: Optional[float] = None,
) -> Dict[str, float]:
    """Aggregates instance uncertainty into robust batch-level telemetry indicators."""
    df_unc = compute_instance_uncertainty(probs, model=model, X=X)
    mean_conf = float(df_unc["confidence"].mean())
    conf_drop = float(val_mean_confidence - mean_conf) if val_mean_confidence is not None else 0.0

    return {
        "mean_confidence": mean_conf,
        "p05_confidence": float(df_unc["confidence"].quantile(0.05)),
        "min_confidence": float(df_unc["confidence"].min()),
        "mean_entropy": float(df_unc["entropy"].mean()),
        "p95_entropy": float(df_unc["entropy"].quantile(0.95)),
        "max_entropy": float(df_unc["entropy"].max()),
        "pct_high_entropy": float((df_unc["entropy"] > 0.70).mean()),
        "pct_low_confidence": float((df_unc["confidence"] < 0.65).mean()),
        "mean_margin": float(df_unc["margin"].mean()),
        "mean_ensemble_variance": float(df_unc["ensemble_variance"].mean()),
        "confidence_drop_vs_val": conf_drop,
    }


def audit_prediction_samples(
    probs: np.ndarray,
    class_labels: Optional[List[str]] = None,
    threshold: float = 0.5,
    high_entropy_cutoff: float = 0.70,
    low_confidence_cutoff: float = 0.65,
) -> pd.DataFrame:
    """Audits individual prediction samples and assigns operator triage tags."""
    labels = class_labels or ["Negative", "Positive"]
    df_unc = compute_instance_uncertainty(probs)
    p1 = probs.ravel() if (probs.ndim == 1 or probs.shape[1] == 1) else probs[:, 1]
    preds = (p1 >= threshold).astype(int)
    pred_names = [labels[p] if p < len(labels) else f"Class {p}" for p in preds]

    audit_rows = []
    for i in range(len(preds)):
        conf = float(df_unc["confidence"].iloc[i])
        ent = float(df_unc["entropy"].iloc[i])
        if ent >= high_entropy_cutoff or conf <= low_confidence_cutoff:
            unc_level, action = "High", "Prediction should be reviewed"
        elif ent >= 0.50 or conf <= 0.80:
            unc_level, action = "Moderate", "Monitor closely"
        else:
            unc_level, action = "Low", "Approved"

        audit_rows.append({
            "Sample Index": i,
            "Prediction": pred_names[i],
            "Confidence": f"{conf * 100:.1f}%",
            "Confidence Value": conf,
            "Shannon Entropy": ent,
            "Uncertainty Level": unc_level,
            "Action Recommendation": action,
        })

    return pd.DataFrame(audit_rows)
