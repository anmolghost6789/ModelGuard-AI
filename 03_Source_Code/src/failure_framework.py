# src/failure_framework.py
"""
Core Multimodal Model Failure Prediction Framework.

Implements:
- Strictly observable, label-free, zero-oracle 3-pillar telemetry vector
  with validation-baseline referencing for cross-domain invariance:
  1. Observable Data Quality (7 features)
  2. Distribution Shift (9 features)
  3. Prediction Uncertainty & Expected Performance Drop (11 features)
- Disjoint non-overlapping evaluation block sampling (zero window-overlap leakage).
- StratifiedGroupKFold cross-validation with inside-fold StandardScaler pipelines.
- Leave-One-Dataset-Out (LODO) cross-domain transfer & Cross-Model transfer.
- Group Attribution Risk Explainer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_pipeline import PreparedDataset
from src.data_quality import ReferenceQualityStats, compute_observable_batch_quality, fit_reference_quality_stats
from src.drift_detector import DistributionShiftDetector
from src.failure_baselines import (
    ValidationCalibrationState,
    estimate_cbpe_macro_f1,
    score_literature_baselines,
)
from src.stress_engine import StressTestEngine
from src.uncertainty import compute_batch_uncertainty_summary

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


META_FEATURE_GROUPS: Dict[str, List[str]] = {
    "quality": [
        "obs_missing_rate",
        "obs_outlier_rate",
        "obs_range_violation_rate",
        "obs_variance_log_ratio",
        "obs_correlation_shift",
        "obs_data_quality_score",
        "quality_drop_vs_val",
    ],
    "drift": [
        "mean_ks_stat",
        "max_ks_stat",
        "mean_psi",
        "max_psi",
        "mean_js_divergence",
        "mean_wasserstein_norm",
        "pct_features_shifted",
        "ks_shift_vs_val",
        "psi_shift_vs_val",
    ],
    "uncertainty": [
        "mean_confidence",
        "p05_confidence",
        "mean_entropy",
        "p95_entropy",
        "pct_high_entropy",
        "pct_low_confidence",
        "mean_margin",
        "mean_ensemble_variance",
        "confidence_drop_vs_val",
        "entropy_shift_vs_val",
        "cbpe_rel_drop_est",
    ],
}

ALL_META_FEATURES: List[str] = (
    META_FEATURE_GROUPS["quality"]
    + META_FEATURE_GROUPS["drift"]
    + META_FEATURE_GROUPS["uncertainty"]
)

# Domain-invariant subset centered against each domain's own clean validation operating point
DOMAIN_INVARIANT_FEATURES: List[str] = [
    "obs_missing_rate",
    "obs_outlier_rate",
    "obs_range_violation_rate",
    "obs_variance_log_ratio",
    "obs_correlation_shift",
    "quality_drop_vs_val",
    "ks_shift_vs_val",
    "psi_shift_vs_val",
    "mean_wasserstein_norm",
    "pct_features_shifted",
    "mean_js_divergence",
    "confidence_drop_vs_val",
    "entropy_shift_vs_val",
    "mean_margin",
    "mean_ensemble_variance",
    "cbpe_rel_drop_est",
]


@dataclass
class ValidationTelemetryRef:
    """Clean validation telemetry operating point (computed strictly without test/future labels)."""

    val_obs_dqs: float
    val_mean_ks: float
    val_mean_psi: float
    val_mean_entropy: float
    val_mean_confidence: float
    val_cbpe_macro_f1: float


def fit_validation_telemetry_ref(
    ds: PreparedDataset,
    primary_model: Any,
    ref_quality: ReferenceQualityStats,
    drift_detector: DistributionShiftDetector,
) -> ValidationTelemetryRef:
    """Computes clean validation baseline telemetry for domain-centered monitoring."""
    X_val_raw = ds.splits["val"]["X_raw"]
    q_val = compute_observable_batch_quality(X_val_raw, ref_quality)
    d_val = drift_detector.compute_overall_drift(X_val_raw)
    X_val_proc = ds.splits["val"]["X_proc"]
    probs_val = primary_model.predict_proba(X_val_proc)[:, 1]
    u_val = compute_batch_uncertainty_summary(probs_val, model=primary_model, X=X_val_proc)
    cbpe_val = estimate_cbpe_macro_f1(probs_val)

    return ValidationTelemetryRef(
        val_obs_dqs=q_val["obs_data_quality_score"],
        val_mean_ks=d_val["mean_ks_stat"],
        val_mean_psi=d_val["mean_psi"],
        val_mean_entropy=u_val["mean_entropy"],
        val_mean_confidence=u_val["mean_confidence"],
        val_cbpe_macro_f1=cbpe_val,
    )


def extract_observable_telemetry_batch(
    X_batch_raw: pd.DataFrame,
    ds: PreparedDataset,
    primary_model: Any,
    ref_quality: ReferenceQualityStats,
    drift_detector: DistributionShiftDetector,
    val_ref: ValidationTelemetryRef,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Extracts the 27 strictly observable, label-free telemetry features from a
    raw incoming batch X_batch_raw before model imputation/scaling.
    Returns (telemetry_dict, y_prob_pos, y_pred).
    """
    q_stats = compute_observable_batch_quality(X_batch_raw, ref_quality)
    d_stats = drift_detector.compute_overall_drift(X_batch_raw)

    X_proc = ds.preprocessor.transform(X_batch_raw)
    probs = primary_model.predict_proba(X_proc)[:, 1]
    preds = (probs >= 0.5).astype(int)

    u_stats = compute_batch_uncertainty_summary(
        probs,
        model=primary_model,
        X=X_proc,
        val_mean_confidence=val_ref.val_mean_confidence,
    )
    cbpe_f1 = estimate_cbpe_macro_f1(probs)
    cbpe_rel_drop = float((val_ref.val_cbpe_macro_f1 - cbpe_f1) / max(val_ref.val_cbpe_macro_f1, 1e-6))

    vec: Dict[str, float] = {
        "obs_missing_rate": q_stats["obs_missing_rate"],
        "obs_outlier_rate": q_stats["obs_outlier_rate"],
        "obs_range_violation_rate": q_stats["obs_range_violation_rate"],
        "obs_variance_log_ratio": q_stats["obs_variance_log_ratio"],
        "obs_correlation_shift": q_stats["obs_correlation_shift"],
        "obs_data_quality_score": q_stats["obs_data_quality_score"],
        "quality_drop_vs_val": float(val_ref.val_obs_dqs - q_stats["obs_data_quality_score"]),
        "mean_ks_stat": d_stats["mean_ks_stat"],
        "max_ks_stat": d_stats["max_ks_stat"],
        "mean_psi": d_stats["mean_psi"],
        "max_psi": d_stats["max_psi"],
        "mean_js_divergence": d_stats["mean_js_divergence"],
        "mean_wasserstein_norm": d_stats["mean_wasserstein_norm"],
        "pct_features_shifted": d_stats["pct_features_shifted"],
        "ks_shift_vs_val": float(d_stats["mean_ks_stat"] - val_ref.val_mean_ks),
        "psi_shift_vs_val": float(d_stats["mean_psi"] - val_ref.val_mean_psi),
        "mean_confidence": u_stats["mean_confidence"],
        "p05_confidence": u_stats["p05_confidence"],
        "mean_entropy": u_stats["mean_entropy"],
        "p95_entropy": u_stats["p95_entropy"],
        "pct_high_entropy": u_stats["pct_high_entropy"],
        "pct_low_confidence": u_stats["pct_low_confidence"],
        "mean_margin": u_stats["mean_margin"],
        "mean_ensemble_variance": u_stats["mean_ensemble_variance"],
        "confidence_drop_vs_val": u_stats["confidence_drop_vs_val"],
        "entropy_shift_vs_val": float(u_stats["mean_entropy"] - val_ref.val_mean_entropy),
        "cbpe_rel_drop_est": cbpe_rel_drop,
    }
    return vec, probs, preds


def generate_disjoint_meta_dataset(
    ds: PreparedDataset,
    primary_model: Any,
    primary_model_name: str,
    cal_state: ValidationCalibrationState,
    window_size: int = 200,
    failure_rel_drop: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Constructs a leakage-free meta-dataset by partitioning (Val + Test) into
    strictly non-overlapping base blocks (unique group_id per block) and
    applying diverse quality, shift, and compound regimes.
    """
    if hasattr(primary_model, "n_jobs"):
        primary_model.n_jobs = 1

    rng = np.random.RandomState(random_state)
    stress = StressTestEngine(random_state=random_state)

    ref_quality = fit_reference_quality_stats(ds.splits["train"]["X_raw"], ds.numerical_cols, ds.categorical_cols)
    drift_detector = DistributionShiftDetector(ds.splits["train"]["X_raw"], ds.numerical_cols, ds.categorical_cols)
    val_ref = fit_validation_telemetry_ref(ds, primary_model, ref_quality, drift_detector)

    ref_rare = {}
    for col in ds.categorical_cols:
        vc = ds.splits["train"]["X_raw"][col].dropna().value_counts()
        if len(vc) > 0:
            ref_rare[col] = vc.index[-1]

    X_pool = pd.concat([ds.splits["val"]["X_raw"], ds.splits["test"]["X_raw"]], ignore_index=True)
    y_pool = pd.concat([ds.splits["val"]["y"], ds.splits["test"]["y"]], ignore_index=True)

    n_blocks = len(X_pool) // window_size
    if n_blocks < 10:
        window_size = max(120, len(X_pool) // 12)
        n_blocks = len(X_pool) // window_size

    regimes = [
        "clean",
        "missing_mild",
        "missing_severe",
        "noise_mild",
        "noise_severe",
        "outliers",
        "cov_shift_pos",
        "cov_shift_neg",
        "cat_shift",
        "imbalance",
        "compound_mod",
        "compound_sev",
    ]

    rows: List[Dict[str, Any]] = []
    baseline_macro_f1 = cal_state.clean_test_macro_f1

    for b_idx in range(n_blocks):
        s_idx = b_idx * window_size
        e_idx = s_idx + window_size
        X_base = X_pool.iloc[s_idx:e_idx].copy().reset_index(drop=True)
        y_base = y_pool.iloc[s_idx:e_idx].copy().reset_index(drop=True)
        group_id = f"{ds.key}_blk_{b_idx}"

        for reg in regimes:
            X_mod = X_base.copy()
            y_mod = y_base.copy()

            if reg == "clean":
                pass
            elif reg == "missing_mild":
                X_mod, _ = stress.apply_missingness(X_mod, missing_rate=float(rng.uniform(0.08, 0.20)))
            elif reg == "missing_severe":
                X_mod, _ = stress.apply_missingness(X_mod, missing_rate=float(rng.uniform(0.30, 0.55)))
            elif reg == "noise_mild":
                X_mod, _ = stress.apply_gaussian_noise(X_mod, ds.numerical_cols, ref_quality.num_stds, noise_scale=float(rng.uniform(0.25, 0.60)))
            elif reg == "noise_severe":
                X_mod, _ = stress.apply_gaussian_noise(X_mod, ds.numerical_cols, ref_quality.num_stds, noise_scale=float(rng.uniform(0.90, 1.80)))
            elif reg == "outliers":
                X_mod, _ = stress.apply_outliers(X_mod, ds.numerical_cols, ref_quality.num_stds, outlier_rate=float(rng.uniform(0.08, 0.25)), magnitude_std=float(rng.uniform(3.5, 6.0)))
            elif reg == "cov_shift_pos":
                X_mod, _ = stress.apply_covariate_shift(X_mod, ds.numerical_cols, ref_quality.num_stds, uniform_shift_std=float(rng.uniform(1.0, 2.5)))
            elif reg == "cov_shift_neg":
                X_mod, _ = stress.apply_covariate_shift(X_mod, ds.numerical_cols, ref_quality.num_stds, uniform_shift_std=float(-rng.uniform(1.0, 2.5)))
            elif reg == "cat_shift":
                X_mod, _ = stress.apply_categorical_shift(X_mod, ds.categorical_cols, ref_rare_values=ref_rare, inflation_rate=float(rng.uniform(0.25, 0.65)))
            elif reg == "imbalance":
                pr = float(rng.choice([rng.uniform(0.08, 0.20), rng.uniform(0.80, 0.92)]))
                X_mod, y_mod, _ = stress.apply_class_imbalance_shift(X_mod, y_mod, pos_ratio=pr)
            elif reg == "compound_mod":
                X_mod, _ = stress.apply_compound_stress(
                    X_mod, ds.numerical_cols, ds.categorical_cols, ref_quality.num_stds, ref_rare,
                    missing_rate=float(rng.uniform(0.10, 0.22)),
                    noise_scale=float(rng.uniform(0.35, 0.80)),
                    shift_std=float(rng.uniform(0.6, 1.4)),
                    outlier_rate=float(rng.uniform(0.04, 0.12)),
                    cat_inflation=float(rng.uniform(0.15, 0.35)),
                )
            elif reg == "compound_sev":
                X_mod, _ = stress.apply_compound_stress(
                    X_mod, ds.numerical_cols, ds.categorical_cols, ref_quality.num_stds, ref_rare,
                    missing_rate=float(rng.uniform(0.25, 0.45)),
                    noise_scale=float(rng.uniform(0.90, 1.60)),
                    shift_std=float(rng.uniform(1.5, 2.6)),
                    outlier_rate=float(rng.uniform(0.10, 0.22)),
                    cat_inflation=float(rng.uniform(0.30, 0.60)),
                )

            tel, probs, preds = extract_observable_telemetry_batch(
                X_mod, ds, primary_model, ref_quality, drift_detector, val_ref
            )
            batch_macro_f1 = float(f1_score(y_mod, preds, average="macro", zero_division=0))
            batch_acc = float(accuracy_score(y_mod, preds))
            rel_drop = float((baseline_macro_f1 - batch_macro_f1) / max(baseline_macro_f1, 1e-9))

            lit_scores = score_literature_baselines(
                probs,
                {"max_psi": tel["max_psi"], "max_ks_stat": tel["max_ks_stat"]},
                cal_state,
                failure_rel_drop=failure_rel_drop,
            )

            row: Dict[str, Any] = {
                "dataset": ds.key,
                "primary_model": primary_model_name,
                "block_id": b_idx,
                "group_id": group_id,
                "regime": reg,
                "batch_size": len(X_mod),
                **tel,
                "baseline_macro_f1": baseline_macro_f1,
                "batch_macro_f1": batch_macro_f1,
                "batch_accuracy": batch_acc,
                "f1_degradation_rel": rel_drop,
                "failure_thresh_10": int(rel_drop >= 0.10),
                "failure_thresh_15": int(rel_drop >= 0.15),
                "failure_thresh_20": int(rel_drop >= 0.20),
                "failure_thresh_25": int(rel_drop >= 0.25),
                "model_failure": int(rel_drop >= failure_rel_drop),
            }
            for bname, bres in lit_scores.items():
                safe_key = bname.split(" (")[0].lower().replace(" ", "_")
                row[f"lit_{safe_key}_risk"] = bres["risk"]
                row[f"lit_{safe_key}_pred"] = bres["pred"]
            rows.append(row)

    return pd.DataFrame(rows)


def evaluate_natural_future_batches(
    ds: PreparedDataset,
    primary_model: Any,
    primary_model_name: str,
    cal_state: ValidationCalibrationState,
    window_size: Optional[int] = None,
    failure_rel_drop: float = 0.15,
) -> pd.DataFrame:
    """Evaluates completely unmodified real-world future/shifted operational batches."""
    if hasattr(primary_model, "n_jobs"):
        primary_model.n_jobs = 1

    w_len = window_size or int(ds.audit_report.get("window_size", 200))
    ref_quality = fit_reference_quality_stats(ds.splits["train"]["X_raw"], ds.numerical_cols, ds.categorical_cols)
    drift_detector = DistributionShiftDetector(ds.splits["train"]["X_raw"], ds.numerical_cols, ds.categorical_cols)
    val_ref = fit_validation_telemetry_ref(ds, primary_model, ref_quality, drift_detector)

    X_fut = ds.splits["future"]["X_raw"]
    y_fut = ds.splits["future"]["y"]
    n_win = len(X_fut) // w_len
    baseline_macro_f1 = cal_state.clean_test_macro_f1

    records: List[Dict[str, Any]] = []
    for w in range(n_win):
        s_i = w * w_len
        e_i = s_i + w_len
        Xw = X_fut.iloc[s_i:e_i].copy().reset_index(drop=True)
        yw = y_fut.iloc[s_i:e_i].copy().reset_index(drop=True)

        tel, probs, preds = extract_observable_telemetry_batch(
            Xw, ds, primary_model, ref_quality, drift_detector, val_ref
        )
        batch_macro_f1 = float(f1_score(yw, preds, average="macro", zero_division=0))
        batch_acc = float(accuracy_score(yw, preds))
        rel_drop = float((baseline_macro_f1 - batch_macro_f1) / max(baseline_macro_f1, 1e-9))

        lit_scores = score_literature_baselines(
            probs,
            {"max_psi": tel["max_psi"], "max_ks_stat": tel["max_ks_stat"]},
            cal_state,
            failure_rel_drop=failure_rel_drop,
        )

        row: Dict[str, Any] = {
            "dataset": ds.key,
            "primary_model": primary_model_name,
            "window": w + 1,
            "batch_size": len(Xw),
            **tel,
            "baseline_macro_f1": baseline_macro_f1,
            "actual_macro_f1": batch_macro_f1,
            "actual_accuracy": batch_acc,
            "f1_degradation_rel": rel_drop,
            "actual_failure": int(rel_drop >= failure_rel_drop),
        }
        for bname, bres in lit_scores.items():
            safe_key = bname.split(" (")[0].lower().replace(" ", "_")
            row[f"lit_{safe_key}_risk"] = bres["risk"]
            row[f"lit_{safe_key}_pred"] = bres["pred"]
        records.append(row)

    return pd.DataFrame(records)


def get_meta_classifiers(random_state: int = 42) -> Dict[str, Any]:
    """Candidate secondary meta-models for label-free failure prediction."""
    models: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=7, min_samples_leaf=3, class_weight="balanced", random_state=random_state, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.06, max_depth=4, random_state=random_state
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.06, subsample=0.85, colsample_bytree=0.85,
            random_state=random_state, eval_metric="logloss", n_jobs=1,
        )
    return models


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.20, 0.80, 61):
        pred = (y_prob >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def evaluate_meta_model_group_cv(
    clf: Any,
    df_meta: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "model_failure",
    group_col: str = "group_id",
    n_splits: int = 5,
) -> Dict[str, Any]:
    """Strict leakage-free StratifiedGroupKFold cross-validation with inside-fold scaling."""
    X = df_meta[feature_cols].reset_index(drop=True)
    y = df_meta[target_col].astype(int).to_numpy()
    groups = df_meta[group_col].astype(str).to_numpy()

    actual_splits = min(n_splits, max(2, len(np.unique(groups))))
    sgkf = StratifiedGroupKFold(n_splits=actual_splits)

    oof_probs = np.zeros(len(X), dtype=float)
    fold_rocs, fold_prs = [], []

    for tr_idx, te_idx in sgkf.split(X, y, groups):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(clf))])
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        probs = pipe.predict_proba(X.iloc[te_idx])[:, 1]
        oof_probs[te_idx] = probs
        if len(np.unique(y[te_idx])) > 1:
            fold_rocs.append(float(roc_auc_score(y[te_idx], probs)))
            fold_prs.append(float(average_precision_score(y[te_idx], probs)))

    opt_thresh = find_optimal_threshold(y, oof_probs)
    y_pred_default = (oof_probs >= 0.50).astype(int)
    y_pred_opt = (oof_probs >= opt_thresh).astype(int)

    final_pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(clf))])
    final_pipe.fit(X, y)
    fitted_clf = final_pipe.named_steps["clf"]
    feat_imp: Dict[str, float] = {}
    if hasattr(fitted_clf, "feature_importances_"):
        feat_imp = {f: float(v) for f, v in zip(feature_cols, fitted_clf.feature_importances_)}
    elif hasattr(fitted_clf, "coef_"):
        feat_imp = {f: float(abs(v)) for f, v in zip(feature_cols, fitted_clf.coef_[0])}

    return {
        "Accuracy": float(accuracy_score(y, y_pred_default)),
        "Balanced Acc": float(balanced_accuracy_score(y, y_pred_default)),
        "Precision": float(precision_score(y, y_pred_default, zero_division=0)),
        "Recall": float(recall_score(y, y_pred_default, zero_division=0)),
        "F1-Score": float(f1_score(y, y_pred_default, zero_division=0)),
        "F1 (Calibrated)": float(f1_score(y, y_pred_opt, zero_division=0)),
        "Optimal Threshold": opt_thresh,
        "ROC-AUC": float(roc_auc_score(y, oof_probs)),
        "PR-AUC": float(average_precision_score(y, oof_probs)),
        "ROC-AUC Mean+-Std": f"{np.mean(fold_rocs):.4f} +- {np.std(fold_rocs):.4f}" if fold_rocs else "N/A",
        "PR-AUC Mean+-Std": f"{np.mean(fold_prs):.4f} +- {np.std(fold_prs):.4f}" if fold_prs else "N/A",
        "Brier Score": float(brier_score_loss(y, oof_probs)),
        "confusion_matrix": confusion_matrix(y, y_pred_default),
        "oof_probs": oof_probs,
        "y_true": y,
        "y_pred_default": y_pred_default,
        "fitted_pipeline": final_pipe,
        "feature_importances": feat_imp,
    }


class FailureExplainer:
    """Decomposes predicted model failure risk across Quality, Drift, and Uncertainty pillars."""

    def __init__(self, fitted_pipeline: Pipeline, feature_cols: List[str] = ALL_META_FEATURES):
        self.pipeline = fitted_pipeline
        self.feature_cols = feature_cols
        self.importances = self._extract_importances()

    def _extract_importances(self) -> Dict[str, float]:
        clf = self.pipeline.named_steps["clf"] if hasattr(self.pipeline, "named_steps") else self.pipeline
        if hasattr(clf, "feature_importances_"):
            imps = np.asarray(clf.feature_importances_, dtype=float)
        elif hasattr(clf, "coef_"):
            imps = np.abs(np.asarray(clf.coef_[0], dtype=float))
        else:
            imps = np.ones(len(self.feature_cols), dtype=float)
        imps = imps / max(imps.sum(), 1e-9)
        return {f: float(v) for f, v in zip(self.feature_cols, imps)}

    def explain_batch(self, telemetry_vec: Dict[str, float], risk_prob: float) -> Dict[str, Any]:
        scaler = self.pipeline.named_steps["scaler"] if hasattr(self.pipeline, "named_steps") else None
        raw_df = pd.DataFrame([{f: telemetry_vec.get(f, 0.0) for f in self.feature_cols}])[self.feature_cols]
        z_vals = np.abs(scaler.transform(raw_df)[0]) if scaler is not None else np.abs(raw_df.to_numpy(dtype=float)[0])

        group_scores = {"quality": 0.0, "drift": 0.0, "uncertainty": 0.0}
        feat_contribs: Dict[str, float] = {}
        for idx, feat in enumerate(self.feature_cols):
            contrib = self.importances[feat] * float(np.clip(z_vals[idx], 0.05, 5.0))
            feat_contribs[feat] = contrib
            for gname, gcols in META_FEATURE_GROUPS.items():
                if feat in gcols:
                    group_scores[gname] += contrib

        tot = max(sum(group_scores.values()), 1e-9)
        pcts = {
            "data_quality_pct": round((group_scores["quality"] / tot) * 100.0, 1),
            "distribution_shift_pct": round((group_scores["drift"] / tot) * 100.0, 1),
            "prediction_uncertainty_pct": round((group_scores["uncertainty"] / tot) * 100.0, 1),
        }
        top5 = sorted(feat_contribs.items(), key=lambda kv: kv[1], reverse=True)[:5]
        return {
            "risk_prob": float(risk_prob),
            "group_percentages": pcts,
            "top_factors": [
                {"feature": f, "value": float(telemetry_vec.get(f, 0.0)), "share_pct": round((c / tot) * 100.0, 1)}
                for f, c in top5
            ],
        }
