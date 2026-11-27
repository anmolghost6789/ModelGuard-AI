# src/failure_baselines.py
"""
Literature Baseline Detectors for Label-Free Model Failure Prediction.

Implements 5 established monitoring / performance estimation baselines from
peer-reviewed literature for fair head-to-head benchmarking against our
proposed multimodal telemetry meta-detector:
1. MSP Thresholding (Hendrycks & Gimpel, ICLR 2017)
2. Difference of Confidences - DoC (Guillory et al., ICCV 2021)
3. Average Thresholded Confidence - ATC (Garg et al., ICLR 2022)
4. Confidence-Based Performance Estimation - CBPE (NannyML / calibrated expectation)
5. Univariate Drift Detector (Rabanser et al., NeurIPS 2019)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ValidationCalibrationState:
    """Reference statistics computed strictly on the clean validation split."""

    val_accuracy: float
    val_macro_f1: float
    val_mean_confidence: float
    atc_threshold: float
    clean_test_macro_f1: float
    clean_test_accuracy: float


def fit_validation_calibration_state(
    val_probs: np.ndarray,
    val_y_true: np.ndarray,
    clean_test_probs: np.ndarray,
    clean_test_y_true: np.ndarray,
) -> ValidationCalibrationState:
    """Calibrates ATC threshold and validation reference metrics without future leakage."""
    vp = np.asarray(val_probs, dtype=float)
    vy = np.asarray(val_y_true, dtype=int)
    v_pred = (vp >= 0.5).astype(int)
    v_conf = np.maximum(vp, 1.0 - vp)
    val_acc = float(accuracy_score(vy, v_pred))
    val_f1 = float(f1_score(vy, v_pred, average="macro", zero_division=0))

    # ATC (Garg et al., ICLR 2022): find quantile threshold t* such that P(conf > t*) == val_acc
    q = float(np.clip(1.0 - val_acc, 0.0, 1.0))
    atc_thresh = float(np.quantile(v_conf, q))

    tp = np.asarray(clean_test_probs, dtype=float)
    ty = np.asarray(clean_test_y_true, dtype=int)
    t_pred = (tp >= 0.5).astype(int)
    test_acc = float(accuracy_score(ty, t_pred))
    test_f1 = float(f1_score(ty, t_pred, average="macro", zero_division=0))

    return ValidationCalibrationState(
        val_accuracy=val_acc,
        val_macro_f1=val_f1,
        val_mean_confidence=float(np.mean(v_conf)),
        atc_threshold=atc_thresh,
        clean_test_macro_f1=test_f1,
        clean_test_accuracy=test_acc,
    )


def estimate_cbpe_macro_f1(batch_probs: np.ndarray) -> float:
    """
    Confidence-Based Performance Estimation (CBPE):
    Estimates expected Macro F1 from predicted positive probabilities p_i
    under probability calibration without ground-truth labels.
    """
    p = np.clip(np.asarray(batch_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    pred = (p >= 0.5).astype(int)

    tp = float(np.sum(p[pred == 1])) if np.any(pred == 1) else 0.0
    fp = float(np.sum((1.0 - p)[pred == 1])) if np.any(pred == 1) else 0.0
    fn = float(np.sum(p[pred == 0])) if np.any(pred == 0) else 0.0
    tn = float(np.sum((1.0 - p)[pred == 0])) if np.any(pred == 0) else 0.0

    f1_pos = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-9)
    f1_neg = (2.0 * tn) / max(2.0 * tn + fn + fp, 1e-9)
    return float(0.5 * (f1_pos + f1_neg))


def score_literature_baselines(
    batch_probs: np.ndarray,
    drift_stats: Dict[str, float],
    cal_state: ValidationCalibrationState,
    failure_rel_drop: float = 0.15,
) -> Dict[str, Dict[str, float]]:
    """
    Computes continuous failure risk scores in [0, 1] and binary predictions
    for all 5 literature baselines on an unlabeled operational batch.
    """
    p = np.clip(np.asarray(batch_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    conf = np.maximum(p, 1.0 - p)
    mean_conf = float(np.mean(conf))

    # 1. MSP Thresholding (Hendrycks & Gimpel, ICLR 2017): lower mean confidence -> higher failure risk
    msp_risk = float(np.clip((1.0 - mean_conf) * 2.0, 0.0, 1.0))
    msp_pred = int(mean_conf < (cal_state.val_mean_confidence * (1.0 - failure_rel_drop)))

    # 2. Difference of Confidences (Guillory et al., ICCV 2021)
    doc_drop = max(0.0, cal_state.val_mean_confidence - mean_conf)
    doc_rel_est = doc_drop / max(cal_state.val_accuracy, 1e-6)
    doc_risk = float(np.clip(doc_rel_est / (2.0 * failure_rel_drop), 0.0, 1.0))
    doc_pred = int(doc_rel_est >= failure_rel_drop)

    # 3. Average Thresholded Confidence (Garg et al., ICLR 2022)
    atc_acc_est = float(np.mean(conf > cal_state.atc_threshold))
    atc_rel_drop = max(0.0, (cal_state.val_accuracy - atc_acc_est) / max(cal_state.val_accuracy, 1e-6))
    atc_risk = float(np.clip(atc_rel_drop / (2.0 * failure_rel_drop), 0.0, 1.0))
    atc_pred = int(atc_rel_drop >= failure_rel_drop)

    # 4. CBPE (NannyML calibrated confusion expectation)
    cbpe_f1_est = estimate_cbpe_macro_f1(p)
    cbpe_rel_drop = max(0.0, (cal_state.clean_test_macro_f1 - cbpe_f1_est) / max(cal_state.clean_test_macro_f1, 1e-6))
    cbpe_risk = float(np.clip(cbpe_rel_drop / (2.0 * failure_rel_drop), 0.0, 1.0))
    cbpe_pred = int(cbpe_rel_drop >= failure_rel_drop)

    # 5. Univariate Drift Detector (Rabanser et al., NeurIPS 2019)
    max_psi = float(drift_stats.get("max_psi", 0.0))
    max_ks = float(drift_stats.get("max_ks_stat", 0.0))
    drift_score = float(np.clip(0.5 * (max_psi / 0.50) + 0.5 * (max_ks / 0.35), 0.0, 1.0))
    drift_pred = int(max_psi >= 0.25 or max_ks >= 0.30)

    return {
        "MSP Confidence (Hendrycks 2017)": {"risk": msp_risk, "pred": msp_pred},
        "DoC (Guillory et al., ICCV 2021)": {"risk": doc_risk, "pred": doc_pred},
        "ATC (Garg et al., ICLR 2022)": {"risk": atc_risk, "pred": atc_pred},
        "CBPE (NannyML)": {"risk": cbpe_risk, "pred": cbpe_pred},
        "Drift Threshold (Rabanser 2019)": {"risk": drift_score, "pred": drift_pred},
    }


def compute_binary_detector_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Computes complete classification and calibration metrics for failure detectors."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.clip(np.asarray(y_score, dtype=float), 0.0, 1.0)
    yp = np.asarray(y_pred, dtype=int)

    has_both = len(np.unique(yt)) > 1
    return {
        "Accuracy": float(accuracy_score(yt, yp)),
        "Balanced Acc": float(balanced_accuracy_score(yt, yp)) if has_both else float(accuracy_score(yt, yp)),
        "Precision": float(precision_score(yt, yp, zero_division=0)),
        "Recall": float(recall_score(yt, yp, zero_division=0)),
        "F1-Score": float(f1_score(yt, yp, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(yt, ys)) if has_both else float("nan"),
        "PR-AUC": float(average_precision_score(yt, ys)) if has_both else float("nan"),
        "Brier Score": float(brier_score_loss(yt, ys)),
    }
