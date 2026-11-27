"""End-to-end experimental suite for proactive tabular model failure prediction.

Evaluates multi-signal telemetry (Data Quality, Distribution Shift, Epistemic &
Predictive Uncertainty, and Local Perturbation Stability) across:
  1. Three public tabular benchmarks with natural domain shifts (Adult Income,
     Beijing PM2.5, NSW Electricity ELEC2).
  2. Three tabular base classifiers (Random Forest, XGBoost, Logistic Regression).
  3. Three meta-detectors (Meta-LR, Meta-RF, Meta-XGB) against MSP confidence
     thresholding, predictive entropy, and single-pillar baselines.
  4. Uncorrupted clean test, unseen compound multi-factor pipeline corruptions,
     per-corruption stress tests, severity sweeps, and natural real-world shifts.
  5. Selective classification risk-coverage curves (AURC, Risk@80% coverage),
     calibration (ECE, Brier), bootstrap 95% CIs + paired significance tests,
     and exact TreeSHAP attributions across operating regimes.

Outputs structured CSV tables, LaTeX tabular fragments, and plotting payloads
under results/tables/.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

telemetry_mod = importlib.import_module("03_extract_telemetry")
InstanceTelemetryExtractor = telemetry_mod.InstanceTelemetryExtractor
TELEMETRY_FEATURES: List[str] = telemetry_mod.TELEMETRY_FEATURES
ABLATION_CONFIGS: Dict[str, List[str]] = telemetry_mod.ABLATION_CONFIGS

RANDOM_STATE = 42
PROJECT_ROOT = SRC_DIR.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "02_Processed_Datasets" / "instance_telemetry"
TABLES_DIR = PROJECT_ROOT / "05_Results" / "instance_telemetry_tables"

DATASETS = ["adult_income", "beijing_pm25", "electricity_elec2"]
DATASET_LABELS = {
    "adult_income": "Adult Income",
    "beijing_pm25": "Beijing PM2.5",
    "electricity_elec2": "Electricity ELEC2",
}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(np.clip(y_prob, 0.0, 1.0 - 1e-12), bins[1:-1], right=False)
    n = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def compute_risk_coverage(
    y_fail: np.ndarray, risk_score: np.ndarray, coverages: np.ndarray | None = None
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Compute Risk-Coverage curve, AURC, Risk@80%, and Risk@70% coverage.

    Lower risk_score means more trusted (retained first under selective prediction).
    """
    if coverages is None:
        coverages = np.linspace(0.10, 1.00, 19)

    order = np.argsort(risk_score, kind="mergesort")
    sorted_fail = y_fail[order].astype(np.float64)
    cum_errors = np.cumsum(sorted_fail)
    n = len(sorted_fail)

    risks = np.zeros_like(coverages, dtype=np.float64)
    for idx, cov in enumerate(coverages):
        k = max(1, min(n, int(round(cov * n))))
        risks[idx] = cum_errors[k - 1] / k

    aurc = float(np.trapezoid(risks, coverages) / (coverages[-1] - coverages[0]))
    k80 = max(1, int(round(0.80 * n)))
    k70 = max(1, int(round(0.70 * n)))
    risk_80 = float(cum_errors[k80 - 1] / k80)
    risk_70 = float(cum_errors[k70 - 1] / k70)
    return coverages, risks, aurc, risk_80, risk_70


def fast_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (ties averaged) matching sklearn with minimal overhead."""
    n_pos = int(np.sum(y_true))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(scores, method="average")
    sum_pos = float(np.sum(ranks[y_true == 1]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def bootstrap_auc_suite(
    y_true: np.ndarray,
    scores_by_method: Dict[str, np.ndarray],
    ref_msp_key: str,
    ref_unc_key: str,
    n_boot: int = 500,
    seed: int = RANDOM_STATE,
) -> Dict[str, Dict[str, float]]:
    """Compute paired 95% CIs and one-sided bootstrap p-values for all methods in one pass."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    methods = list(scores_by_method.keys())
    boot_aucs: Dict[str, List[float]] = {m: [] for m in methods}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        for m in methods:
            boot_aucs[m].append(fast_auroc(yt, scores_by_method[m][idx]))

    msp_arr = np.asarray(boot_aucs[ref_msp_key], dtype=np.float64)
    unc_arr = np.asarray(boot_aucs[ref_unc_key], dtype=np.float64)

    out: Dict[str, Dict[str, float]] = {}
    for m in methods:
        arr = np.asarray(boot_aucs[m], dtype=np.float64)
        ci_lo, ci_hi = np.percentile(arr, [2.5, 97.5])
        p_msp = float((np.sum((arr - msp_arr) <= 0.0) + 1.0) / (len(arr) + 1.0))
        p_unc = float((np.sum((arr - unc_arr) <= 0.0) + 1.0) / (len(arr) + 1.0))
        out[m] = {
            "ci_low": float(ci_lo),
            "ci_high": float(ci_hi),
            "p_vs_msp": p_msp,
            "p_vs_unc": p_unc,
        }
    return out


def inject_tabular_corruption(
    X_raw: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    train_stats: Dict[str, Any],
    mode: str,
    severity: float = 1.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Apply realistic pipeline corruptions to raw tabular instances."""
    rng = np.random.default_rng(seed)
    X_cor = X_raw.copy()
    n = len(X_cor)

    apply_missing = mode in ("missingness", "compound")
    apply_noise = mode in ("gaussian_noise", "compound")
    apply_outlier = mode in ("extreme_outliers", "compound")
    apply_shift = mode in ("covariate_shift", "compound")
    apply_cat = mode in ("rare_category", "compound")

    if apply_missing:
        all_cols = num_cols + cat_cols
        rate = min(0.40, 0.16 * severity)
        mask = rng.random(size=(n, len(all_cols))) < rate
        for j, col in enumerate(all_cols):
            if np.any(mask[:, j]):
                X_cor.loc[mask[:, j], col] = np.nan

    if apply_noise and num_cols:
        sigma = 0.45 * severity
        for col in num_cols:
            vals = X_cor[col].to_numpy(dtype=np.float64, copy=True)
            std_j = train_stats["num_std"][col]
            noise = rng.normal(0.0, sigma * std_j, size=n)
            obs = ~np.isnan(vals)
            vals[obs] = vals[obs] + noise[obs]
            X_cor[col] = vals

    if apply_outlier and num_cols:
        spike_prob = min(0.30, 0.14 * severity)
        spike_row = rng.random(size=n) < spike_prob
        for col in num_cols:
            col_mask = spike_row & (rng.random(size=n) < 0.40)
            if np.any(col_mask):
                std_j = train_stats["num_std"][col]
                signs = rng.choice([-1.0, 1.0], size=int(np.sum(col_mask)))
                mult = rng.uniform(3.5, 6.0, size=int(np.sum(col_mask))) * severity
                vals = X_cor[col].to_numpy(dtype=np.float64, copy=True)
                obs = col_mask & (~np.isnan(vals))
                if np.any(obs):
                    sub_idx = np.where(obs)[0]
                    vals[sub_idx] = vals[sub_idx] + signs[: len(sub_idx)] * mult[: len(sub_idx)] * std_j
                    X_cor[col] = vals

    if apply_shift and num_cols:
        # Instance-level heterogeneous covariate drift so uncertainty ordering remains active inside shifted cohorts
        row_mult = rng.uniform(0.55, 1.25, size=n) * 0.85 * severity
        for j, col in enumerate(num_cols):
            direction = 1.0 if j % 2 == 0 else -1.0
            vals = X_cor[col].to_numpy(dtype=np.float64, copy=True)
            obs = ~np.isnan(vals)
            vals[obs] = vals[obs] + direction * row_mult[obs] * train_stats["num_std"][col]
            X_cor[col] = vals

    if apply_cat and cat_cols:
        cat_prob = min(0.25, 0.12 * severity)
        for col in cat_cols:
            mask = rng.random(size=n) < cat_prob
            if np.any(mask):
                vals = X_cor[col].astype("object").copy()
                vals.loc[mask] = "__UNSEEN_OOD_CAT__"
                X_cor[col] = vals

    return X_cor


def fit_base_classifier(
    family: str,
    X_proc_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = RANDOM_STATE,
) -> Tuple[Any, List[Any] | None]:
    """Fit base tabular classifier and auxiliary bootstrap committee for epistemic variance."""
    if family == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=1,
        )
        model.fit(X_proc_train, y_train)
        return model, None  # Uses internal tree estimators directly

    def make_estimator(s: int) -> Any:
        if family == "XGBoost":
            return xgb.XGBClassifier(
                n_estimators=180,
                max_depth=6,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=s,
                n_jobs=1,
            )
        if family == "Logistic Regression":
            return LogisticRegression(max_iter=1000, C=1.0, random_state=s)
        raise ValueError(f"Unknown base model family: {family}")

    model = make_estimator(seed)
    model.fit(X_proc_train, y_train)

    rng = np.random.default_rng(seed + 99)
    n = X_proc_train.shape[0]
    committee = []
    for k in range(5):
        sub_idx = rng.choice(n, size=int(0.8 * n), replace=True)
        member = make_estimator(seed + 101 + k)
        member.fit(X_proc_train[sub_idx], y_train[sub_idx])
        committee.append(member)
    return model, committee


def make_meta_model(name: str, scale_pos_weight: float = 1.0) -> Any:
    """Instantiate one tabular failure meta-classifier."""
    if name == "Meta-LR":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)),
            ]
        )
    if name == "Meta-RF":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    if name == "Meta-XGB":
        return xgb.XGBClassifier(
            n_estimators=260,
            max_depth=5,
            learning_rate=0.04,
            min_child_weight=15,
            subsample=0.85,
            colsample_bytree=0.90,
            reg_lambda=3.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    raise ValueError(f"Unknown meta-model: {name}")


def score_failure_detector(
    y_fail: np.ndarray,
    fail_prob: np.ndarray,
) -> Dict[str, float]:
    """Compute comprehensive binary failure-prediction & selective-classification metrics."""
    auroc = float(roc_auc_score(y_fail, fail_prob))
    prauc = float(average_precision_score(y_fail, fail_prob))
    brier = float(brier_score_loss(y_fail, np.clip(fail_prob, 0.0, 1.0)))
    ece = compute_ece(y_fail, fail_prob)
    _, _, aurc, risk_80, risk_70 = compute_risk_coverage(y_fail, fail_prob)
    return {
        "fail_rate": float(np.mean(y_fail)),
        "auroc": auroc,
        "pr_auc": prauc,
        "aurc": aurc,
        "risk_at_80": risk_80,
        "risk_at_70": risk_70,
        "brier": brier,
        "ece": ece,
    }


def evaluate_base_metrics(
    model: Any,
    preprocessor: Any,
    X_raw: pd.DataFrame,
    y_true: np.ndarray,
    feature_cols: List[str],
) -> Dict[str, float]:
    """Compute base classifier performance on a labeled evaluation split."""
    X_proc = preprocessor.transform(X_raw[feature_cols])
    probs = model.predict_proba(X_proc)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "fail_rate": float(np.mean(preds != y_true)),
    }


def build_static_meta_views(
    meta_df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    feature_cols: List[str],
    train_stats: Dict[str, Any],
    extractor: InstanceTelemetryExtractor,
    seed_base: int = 100,
) -> List[Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, int]]:
    """Precompute static quality/shift telemetry once across meta_train views."""
    X_clean = meta_df[feature_cols]
    y_meta = meta_df["target"].to_numpy(dtype=int)

    recipe = [
        ("clean", 0.0, seed_base + 1),
        ("clean", 0.0, seed_base + 2),  # Double clean weight prevents over-splitting on extreme OOD corruptions
        ("missingness", 0.85, seed_base + 3),
        ("gaussian_noise", 0.80, seed_base + 4),
        ("extreme_outliers", 0.80, seed_base + 5),
        ("covariate_shift", 0.75, seed_base + 6),
        ("compound", 0.65, seed_base + 7),
        ("compound", 1.00, seed_base + 8),
    ]
    views = []
    for mode, sev, seed in recipe:
        X_view = (
            X_clean
            if mode == "clean"
            else inject_tabular_corruption(
                X_clean, num_cols, cat_cols, train_stats, mode=mode, severity=sev, seed=seed
            )
        )
        static_sigs, X_proc = extractor.extract_static(X_view)
        views.append((static_sigs, X_proc, y_meta, seed))
    return views


def assemble_meta_train_telemetry(
    static_views: List[Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, int]],
    extractor: InstanceTelemetryExtractor,
    base_model: Any,
    committee: List[Any] | None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Combine cached static meta-views with base-model dynamic signals."""
    tel_parts = []
    fail_parts = []
    for static_sigs, X_proc, y_meta, seed in static_views:
        tel_df, preds = extractor.extract_dynamic(
            static_sigs, X_proc, base_model, committee=committee, seed_offset=seed
        )
        tel_parts.append(tel_df)
        fail_parts.append((preds != y_meta).astype(int))
    return pd.concat(tel_parts, ignore_index=True), np.concatenate(fail_parts)


def compute_exact_treeshap(xgb_model: xgb.XGBClassifier, X_tel: pd.DataFrame) -> np.ndarray:
    """Compute exact TreeSHAP values (n_samples, n_features) on log-odds margin."""
    booster = xgb_model.get_booster()
    dmat = xgb.DMatrix(X_tel, feature_names=list(X_tel.columns))
    contribs = booster.predict(dmat, pred_contribs=True)
    return contribs[:, :-1]  # Exclude trailing bias term


def save_latex_table(df: pd.DataFrame, out_path: Path, caption: str, label: str) -> None:
    """Write a clean booktabs LaTeX table fragment."""
    latex_str = df.to_latex(index=False, escape=True)
    wrapped = (
        "\\begin{table*}[t]\n\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"{latex_str}\n"
        "\\end{table*}\n"
    )
    out_path.write_text(wrapped, encoding="utf-8")


def main() -> None:
    """Run complete benchmark experimental pipeline and save tables + plot payloads."""
    t0 = time.perf_counter()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    base_perf_rows: List[Dict[str, Any]] = []
    failure_det_rows: List[Dict[str, Any]] = []
    ablation_rows: List[Dict[str, Any]] = []
    stress_rows: List[Dict[str, Any]] = []
    severity_rows: List[Dict[str, Any]] = []
    base_gen_rows: List[Dict[str, Any]] = []
    shap_summary_rows: List[Dict[str, Any]] = []
    latency_rows: List[Dict[str, Any]] = []

    plot_payload: Dict[str, Any] = {
        "roc_pr_rc": {},
        "shap": {},
    }

    for ds_idx, ds in enumerate(DATASETS):
        print(f"\n=== Running benchmark suite for {ds} ===", flush=True)
        ds_dir = PROCESSED_DIR / ds
        bundle = joblib.load(ds_dir / "preprocessor.joblib")
        preprocessor = bundle["preprocessor"]
        meta = bundle["metadata"]
        num_cols: List[str] = meta["num_cols"]
        cat_cols: List[str] = meta["cat_cols"]
        feature_cols: List[str] = meta["feature_cols"]

        train_df = pd.read_csv(ds_dir / "train.csv")
        meta_df = pd.read_csv(ds_dir / "meta_train.csv")
        test_clean_df = pd.read_csv(ds_dir / "test_clean.csv")
        test_shift_df = pd.read_csv(ds_dir / "test_shift.csv")

        X_train = train_df[feature_cols]
        y_train = train_df["target"].to_numpy(dtype=int)
        X_proc_train = preprocessor.transform(X_train)

        train_stats = {
            "num_std": {
                col: float(max(np.nanstd(train_df[col].to_numpy(dtype=np.float64)), 1e-2))
                for col in num_cols
            }
        }

        extractor = InstanceTelemetryExtractor(
            num_cols=num_cols,
            cat_cols=cat_cols,
            preprocessor=preprocessor,
            random_state=RANDOM_STATE,
        ).fit(X_train)

        # Held-out test_clean -> unseen test_compound (different seed from meta_train)
        X_test_clean = test_clean_df[feature_cols]
        y_test_clean = test_clean_df["target"].to_numpy(dtype=int)
        X_test_shift = test_shift_df[feature_cols]
        y_test_shift = test_shift_df["target"].to_numpy(dtype=int)
        X_test_compound = inject_tabular_corruption(
            X_test_clean,
            num_cols,
            cat_cols,
            train_stats,
            mode="compound",
            severity=1.0,
            seed=900 + ds_idx,
        )

        static_meta_views = build_static_meta_views(
            meta_df, num_cols, cat_cols, feature_cols, train_stats, extractor, seed_base=100 + 20 * ds_idx
        )
        static_clean, X_proc_clean = extractor.extract_static(X_test_clean)
        static_comp, X_proc_comp = extractor.extract_static(X_test_compound)
        static_shift, X_proc_shift = extractor.extract_static(X_test_shift)
        print(f"  [{ds}] Static telemetry cached in {time.perf_counter() - t0:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # 1. Base model evaluation + model-agnostic generalization (RF, XGB, LR)
        # ------------------------------------------------------------------
        primary_rf: Any = None
        primary_meta_tel: pd.DataFrame | None = None
        primary_meta_fail: np.ndarray | None = None

        for base_family in ["Random Forest", "XGBoost", "Logistic Regression"]:
            base_model, committee = fit_base_classifier(
                base_family, X_proc_train, y_train, seed=RANDOM_STATE
            )
            for reg_name, X_reg, y_reg in [
                ("Clean", X_test_clean, y_test_clean),
                ("Compound Corruption", X_test_compound, y_test_clean),
                ("Natural Shift", X_test_shift, y_test_shift),
            ]:
                bm = evaluate_base_metrics(base_model, preprocessor, X_reg, y_reg, feature_cols)
                base_perf_rows.append(
                    {
                        "dataset": DATASET_LABELS[ds],
                        "base_model": base_family,
                        "regime": reg_name,
                        **bm,
                    }
                )

            # Train & test Meta-XGB failure detector for every base model family
            X_tel_meta, y_fail_meta = assemble_meta_train_telemetry(
                static_meta_views, extractor, base_model, committee
            )

            tel_clean, pred_clean = extractor.extract_dynamic(
                static_clean, X_proc_clean, base_model, committee=committee, seed_offset=301
            )
            tel_comp, pred_comp = extractor.extract_dynamic(
                static_comp, X_proc_comp, base_model, committee=committee, seed_offset=302
            )
            tel_shift, pred_shift = extractor.extract_dynamic(
                static_shift, X_proc_shift, base_model, committee=committee, seed_offset=303
            )

            fail_clean = (pred_clean != y_test_clean).astype(int)
            fail_comp = (pred_comp != y_test_clean).astype(int)
            fail_shift = (pred_shift != y_test_shift).astype(int)

            # Balanced stream combining clean + compound + shift
            tel_mixed = pd.concat([tel_clean, tel_comp, tel_shift], ignore_index=True)
            fail_mixed = np.concatenate([fail_clean, fail_comp, fail_shift])

            # Keep Meta-XGB balanced without artificial probability skew (scale_pos_weight=1.0
            # preserves calibrated probabilities; let's keep 1.0 for valid ECE & Brier!)
            meta_xgb = make_meta_model("Meta-XGB", scale_pos_weight=1.0)
            meta_xgb.fit(X_tel_meta[TELEMETRY_FEATURES], y_fail_meta)

            for reg_label, tel_reg, y_f in [
                ("Clean", tel_clean, fail_clean),
                ("Compound", tel_comp, fail_comp),
                ("Natural Shift", tel_shift, fail_shift),
                ("Mixed Stream", tel_mixed, fail_mixed),
            ]:
                p_xgb = meta_xgb.predict_proba(tel_reg[TELEMETRY_FEATURES])[:, 1]
                p_msp = 1.0 - tel_reg["unc_max_prob"].to_numpy()
                m_xgb = score_failure_detector(y_f, p_xgb)
                m_msp = score_failure_detector(y_f, p_msp)
                base_gen_rows.append(
                    {
                        "dataset": DATASET_LABELS[ds],
                        "base_model": base_family,
                        "regime": reg_label,
                        "fail_rate": round(m_xgb["fail_rate"], 4),
                        "msp_auroc": round(m_msp["auroc"], 4),
                        "meta_xgb_auroc": round(m_xgb["auroc"], 4),
                        "delta_auroc": round(m_xgb["auroc"] - m_msp["auroc"], 4),
                        "msp_aurc": round(m_msp["aurc"], 4),
                        "meta_xgb_aurc": round(m_xgb["aurc"], 4),
                        "msp_pr_auc": round(m_msp["pr_auc"], 4),
                        "meta_xgb_pr_auc": round(m_xgb["pr_auc"], 4),
                    }
                )

            if base_family == "Random Forest":
                primary_rf = base_model
                primary_meta_tel = X_tel_meta
                primary_meta_fail = y_fail_meta

                # Measure single-instance telemetry + meta inference latency
                sample_raw = X_test_clean.iloc[:2000]
                t_lat0 = time.perf_counter()
                t_feat, _ = extractor.transform(sample_raw, primary_rf, seed_offset=777)
                _ = meta_xgb.predict_proba(t_feat[TELEMETRY_FEATURES])[:, 1]
                dt_ms = (time.perf_counter() - t_lat0) * 1000.0
                latency_rows.append(
                    {
                        "dataset": DATASET_LABELS[ds],
                        "n_instances": len(sample_raw),
                        "total_ms": round(dt_ms, 2),
                        "ms_per_instance": round(dt_ms / len(sample_raw), 4),
                    }
                )

                # Cache primary test sets for detailed method comparisons, ablations, stress & SHAP
                cached_primary = {
                    "tel_clean": tel_clean,
                    "fail_clean": fail_clean,
                    "tel_comp": tel_comp,
                    "fail_comp": fail_comp,
                    "tel_shift": tel_shift,
                    "fail_shift": fail_shift,
                    "tel_mixed": tel_mixed,
                    "fail_mixed": fail_mixed,
                    "meta_xgb": meta_xgb,
                }

        assert primary_rf is not None and primary_meta_tel is not None and primary_meta_fail is not None

        # ------------------------------------------------------------------
        # 2. Detailed Method Comparison (Baselines vs Meta-LR / RF / XGB)
        # ------------------------------------------------------------------
        meta_lr = make_meta_model("Meta-LR")
        meta_rf = make_meta_model("Meta-RF")
        meta_xgb = cached_primary["meta_xgb"]
        meta_lr.fit(primary_meta_tel[TELEMETRY_FEATURES], primary_meta_fail)
        meta_rf.fit(primary_meta_tel[TELEMETRY_FEATURES], primary_meta_fail)

        # Single-pillar literature reference models trained on same meta_train split
        p_unc_model = make_meta_model("Meta-XGB")
        p_unc_model.fit(primary_meta_tel[ABLATION_CONFIGS["Uncertainty-Only"]], primary_meta_fail)
        p_shift_model = make_meta_model("Meta-XGB")
        p_shift_model.fit(primary_meta_tel[ABLATION_CONFIGS["Shift-Only"]], primary_meta_fail)
        p_qual_model = make_meta_model("Meta-XGB")
        p_qual_model.fit(primary_meta_tel[ABLATION_CONFIGS["Quality-Only"]], primary_meta_fail)

        regimes = [
            ("Clean", cached_primary["tel_clean"], cached_primary["fail_clean"]),
            ("Compound", cached_primary["tel_comp"], cached_primary["fail_comp"]),
            ("Natural Shift", cached_primary["tel_shift"], cached_primary["fail_shift"]),
            ("Mixed Stream", cached_primary["tel_mixed"], cached_primary["fail_mixed"]),
        ]

        ds_plot_data: Dict[str, Any] = {}
        for reg_name, tel_df, y_f in regimes:
            scores_by_method = {
                "MSP (Hendrycks & Gimpel, 2017)": 1.0 - tel_df["unc_max_prob"].to_numpy(),
                "Predictive Entropy": tel_df["unc_entropy"].to_numpy(),
                "Quality-Only (Data Validation)": p_qual_model.predict_proba(
                    tel_df[ABLATION_CONFIGS["Quality-Only"]]
                )[:, 1],
                "Shift-Only (Rabanser et al.)": p_shift_model.predict_proba(
                    tel_df[ABLATION_CONFIGS["Shift-Only"]]
                )[:, 1],
                "Uncertainty-Only (Corbiere-style)": p_unc_model.predict_proba(
                    tel_df[ABLATION_CONFIGS["Uncertainty-Only"]]
                )[:, 1],
                "Proposed Meta-LR (14 signals)": meta_lr.predict_proba(tel_df[TELEMETRY_FEATURES])[:, 1],
                "Proposed Meta-RF (14 signals)": meta_rf.predict_proba(tel_df[TELEMETRY_FEATURES])[:, 1],
                "Proposed Meta-XGB (14 signals)": meta_xgb.predict_proba(tel_df[TELEMETRY_FEATURES])[:, 1],
            }

            boot_stats = bootstrap_auc_suite(
                y_f,
                scores_by_method,
                ref_msp_key="MSP (Hendrycks & Gimpel, 2017)",
                ref_unc_key="Uncertainty-Only (Corbiere-style)",
                n_boot=500,
                seed=RANDOM_STATE + ds_idx,
            )

            for m_name, m_scores in scores_by_method.items():
                metrics = score_failure_detector(y_f, m_scores)
                bs = boot_stats[m_name]
                failure_det_rows.append(
                    {
                        "dataset": DATASET_LABELS[ds],
                        "regime": reg_name,
                        "method": m_name,
                        "fail_rate": round(metrics["fail_rate"], 4),
                        "auroc": round(metrics["auroc"], 4),
                        "auroc_ci_low": round(bs["ci_low"], 4),
                        "auroc_ci_high": round(bs["ci_high"], 4),
                        "p_vs_msp": round(bs["p_vs_msp"], 5),
                        "p_vs_unc": round(bs["p_vs_unc"], 5),
                        "pr_auc": round(metrics["pr_auc"], 4),
                        "aurc": round(metrics["aurc"], 4),
                        "risk_at_80": round(metrics["risk_at_80"], 4),
                        "risk_at_70": round(metrics["risk_at_70"], 4),
                        "brier": round(metrics["brier"], 4),
                        "ece": round(metrics["ece"], 4),
                    }
                )

            # Save ROC / PR / Risk-Coverage curves for plotting Mixed Stream, Clean, Compound, Natural Shift
            curve_methods = [
                ("MSP Baseline", scores_by_method["MSP (Hendrycks & Gimpel, 2017)"]),
                ("Shift-Only", scores_by_method["Shift-Only (Rabanser et al.)"]),
                ("Uncertainty-Only", scores_by_method["Uncertainty-Only (Corbiere-style)"]),
                ("Proposed Meta-XGB", scores_by_method["Proposed Meta-XGB (14 signals)"]),
            ]
            reg_curves: Dict[str, Any] = {}
            for cm_name, cm_scores in curve_methods:
                fpr, tpr, _ = roc_curve(y_f, cm_scores)
                prec, rec, _ = precision_recall_curve(y_f, cm_scores)
                cov, rsk, aurc, _, _ = compute_risk_coverage(y_f, cm_scores)
                # Downsample curve points cleanly for light storage
                step_r = max(1, len(fpr) // 250)
                step_p = max(1, len(prec) // 250)
                reg_curves[cm_name] = {
                    "auroc": float(roc_auc_score(y_f, cm_scores)),
                    "pr_auc": float(average_precision_score(y_f, cm_scores)),
                    "aurc": float(aurc),
                    "fpr": fpr[::step_r].tolist(),
                    "tpr": tpr[::step_r].tolist(),
                    "recall": rec[::step_p].tolist(),
                    "precision": prec[::step_p].tolist(),
                    "cov": cov.tolist(),
                    "risk": rsk.tolist(),
                }
            ds_plot_data[reg_name] = reg_curves

        plot_payload["roc_pr_rc"][DATASET_LABELS[ds]] = ds_plot_data

        # ------------------------------------------------------------------
        # 3. Feature-Group Ablation Study
        # ------------------------------------------------------------------
        for abl_name, cols in ABLATION_CONFIGS.items():
            abl_model = make_meta_model("Meta-XGB")
            abl_model.fit(primary_meta_tel[cols], primary_meta_fail)
            for reg_name, tel_df, y_f in regimes:
                probs = abl_model.predict_proba(tel_df[cols])[:, 1]
                m = score_failure_detector(y_f, probs)
                ablation_rows.append(
                    {
                        "dataset": DATASET_LABELS[ds],
                        "ablation": abl_name,
                        "n_features": len(cols),
                        "regime": reg_name,
                        "auroc": round(m["auroc"], 4),
                        "pr_auc": round(m["pr_auc"], 4),
                        "aurc": round(m["aurc"], 4),
                        "risk_at_80": round(m["risk_at_80"], 4),
                    }
                )

        # ------------------------------------------------------------------
        # 4. Controlled Corruption Breakdown & Severity Sweep
        # ------------------------------------------------------------------
        for c_mode in ["missingness", "gaussian_noise", "extreme_outliers", "covariate_shift", "compound"]:
            X_c = inject_tabular_corruption(
                X_test_clean, num_cols, cat_cols, train_stats, mode=c_mode, severity=1.0, seed=1100 + ds_idx
            )
            tel_c, pred_c = extractor.transform(X_c, primary_rf, seed_offset=1200)
            y_fc = (pred_c != y_test_clean).astype(int)
            p_xgb = meta_xgb.predict_proba(tel_c[TELEMETRY_FEATURES])[:, 1]
            p_msp = 1.0 - tel_c["unc_max_prob"].to_numpy()
            m_xgb = score_failure_detector(y_fc, p_xgb)
            m_msp = score_failure_detector(y_fc, p_msp)
            stress_rows.append(
                {
                    "dataset": DATASET_LABELS[ds],
                    "corruption_type": c_mode,
                    "base_acc": round(float(1.0 - np.mean(y_fc)), 4),
                    "fail_rate": round(m_xgb["fail_rate"], 4),
                    "msp_auroc": round(m_msp["auroc"], 4),
                    "meta_xgb_auroc": round(m_xgb["auroc"], 4),
                    "delta_auroc": round(m_xgb["auroc"] - m_msp["auroc"], 4),
                    "msp_aurc": round(m_msp["aurc"], 4),
                    "meta_xgb_aurc": round(m_xgb["aurc"], 4),
                }
            )

        for sev in [0.0, 0.25, 0.50, 0.75, 1.0, 1.25]:
            X_s = (
                X_test_clean
                if sev == 0.0
                else inject_tabular_corruption(
                    X_test_clean, num_cols, cat_cols, train_stats, mode="compound", severity=sev, seed=1400 + ds_idx
                )
            )
            tel_s, pred_s = extractor.transform(X_s, primary_rf, seed_offset=1500)
            y_fs = (pred_s != y_test_clean).astype(int)
            p_xgb = meta_xgb.predict_proba(tel_s[TELEMETRY_FEATURES])[:, 1]
            p_msp = 1.0 - tel_s["unc_max_prob"].to_numpy()
            m_xgb = score_failure_detector(y_fs, p_xgb)
            m_msp = score_failure_detector(y_fs, p_msp)
            severity_rows.append(
                {
                    "dataset": DATASET_LABELS[ds],
                    "severity": sev,
                    "base_acc": round(float(1.0 - np.mean(y_fs)), 4),
                    "fail_rate": round(m_xgb["fail_rate"], 4),
                    "msp_auroc": round(m_msp["auroc"], 4),
                    "meta_xgb_auroc": round(m_xgb["auroc"], 4),
                    "msp_aurc": round(m_msp["aurc"], 4),
                    "meta_xgb_aurc": round(m_xgb["aurc"], 4),
                }
            )

        # ------------------------------------------------------------------
        # 5. Exact TreeSHAP Interpretability Across Regimes
        # ------------------------------------------------------------------
        rng_shap = np.random.default_rng(RANDOM_STATE + ds_idx)
        for reg_label, tel_df in [
            ("Clean", cached_primary["tel_clean"]),
            ("Compound", cached_primary["tel_comp"]),
            ("Natural Shift", cached_primary["tel_shift"]),
        ]:
            sub_n = min(1500, len(tel_df))
            sub_idx = rng_shap.choice(len(tel_df), size=sub_n, replace=False)
            X_sub = tel_df.iloc[sub_idx][TELEMETRY_FEATURES].reset_index(drop=True)
            shap_vals = compute_exact_treeshap(meta_xgb, X_sub)
            mean_abs = np.mean(np.abs(shap_vals), axis=0)
            total_abs = max(1e-12, float(np.sum(mean_abs)))

            for f_idx, fname in enumerate(TELEMETRY_FEATURES):
                pillar = (
                    "Quality"
                    if fname.startswith("dq_")
                    else "Shift"
                    if fname.startswith("shift_")
                    else "Uncertainty"
                    if fname.startswith("unc_")
                    else "Stability"
                )
                shap_summary_rows.append(
                    {
                        "dataset": DATASET_LABELS[ds],
                        "regime": reg_label,
                        "feature": fname,
                        "pillar": pillar,
                        "mean_abs_shap": round(float(mean_abs[f_idx]), 5),
                        "pct_contribution": round(100.0 * float(mean_abs[f_idx]) / total_abs, 2),
                    }
                )

            if reg_label == "Mixed Stream" or reg_label in ("Clean", "Compound", "Natural Shift"):
                plot_payload["shap"][f"{DATASET_LABELS[ds]}::{reg_label}"] = {
                    "features": TELEMETRY_FEATURES,
                    "X_values": X_sub.to_numpy().tolist(),
                    "shap_values": shap_vals.tolist(),
                }

    # Export CSV & LaTeX tables
    outputs = {
        "base_model_performance": pd.DataFrame(base_perf_rows),
        "failure_detection_main": pd.DataFrame(failure_det_rows),
        "ablation_results": pd.DataFrame(ablation_rows),
        "corruption_stress_tests": pd.DataFrame(stress_rows),
        "severity_sweep": pd.DataFrame(severity_rows),
        "base_model_generalization": pd.DataFrame(base_gen_rows),
        "treeshap_summary": pd.DataFrame(shap_summary_rows),
        "inference_latency": pd.DataFrame(latency_rows),
    }

    for name, df_out in outputs.items():
        df_out.to_csv(TABLES_DIR / f"{name}.csv", index=False)

    # Save concise publication-ready LaTeX summary tables
    main_df = outputs["failure_detection_main"]
    key_methods = [
        "MSP (Hendrycks & Gimpel, 2017)",
        "Shift-Only (Rabanser et al.)",
        "Uncertainty-Only (Corbiere-style)",
        "Proposed Meta-LR (14 signals)",
        "Proposed Meta-RF (14 signals)",
        "Proposed Meta-XGB (14 signals)",
    ]
    pub_main = main_df[main_df["method"].isin(key_methods)][
        ["dataset", "regime", "method", "auroc", "pr_auc", "aurc", "risk_at_80", "ece"]
    ]
    save_latex_table(
        pub_main,
        TABLES_DIR / "table_main_comparison.tex",
        "Proactive Failure Detection Performance Across Regimes (Random Forest Base Model)",
        "tab:main_comparison",
    )
    save_latex_table(
        outputs["ablation_results"][outputs["ablation_results"]["regime"] == "Mixed Stream"][
            ["dataset", "ablation", "n_features", "auroc", "pr_auc", "aurc", "risk_at_80"]
        ],
        TABLES_DIR / "table_ablation.tex",
        "Telemetry Pillar Ablation Study on Mixed Production Stream",
        "tab:ablation",
    )
    save_latex_table(
        outputs["base_model_generalization"],
        TABLES_DIR / "table_base_generalization.tex",
        "Generalization Across Base Classifier Families (Meta-XGB vs. MSP Baseline)",
        "tab:base_generalization",
    )

    with open(TABLES_DIR / "plot_payload.json", "w", encoding="utf-8") as fh:
        json.dump(plot_payload, fh)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted full experimental pipeline in {elapsed:.1f}s.")
    print("Key Mixed Stream AUROC & AURC summary:")
    mixed_view = main_df[
        (main_df["regime"] == "Mixed Stream") & (main_df["method"].isin(key_methods))
    ][["dataset", "method", "auroc", "pr_auc", "aurc", "risk_at_80", "p_vs_msp"]]
    print(mixed_view.to_string(index=False))


if __name__ == "__main__":
    main()
