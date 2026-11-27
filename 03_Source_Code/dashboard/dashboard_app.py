"""
ModelGuard-AI Interactive Research Dashboard
==========================================
Interactive Streamlit interface for exploring multi-dataset ML model failure
prediction using Observable Data Quality, Distribution Shift, and Uncertainty.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SRC_PARENT = ROOT_DIR / "03_Source_Code"
for p in (str(ROOT_DIR), str(SRC_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data_pipeline import DATASET_LOADERS, PreparedDataset
from src.data_profiler import DatasetProfiler
from src.data_quality import DataQualityAnalyzer, fit_reference_quality_stats
from src.drift_detector import DistributionShiftDetector
from src.failure_framework import (
    ALL_META_FEATURES,
    FailureExplainer,
    extract_observable_telemetry_batch,
    fit_validation_telemetry_ref,
)
from src.stress_engine import StressTestEngine

RES_DIR = ROOT_DIR / "05_Results"
TBL_DIR = RES_DIR / "batch_monitoring_tables"
FIG_DIR = RES_DIR / "batch_monitoring_figures"
MDL_DIR = ROOT_DIR / "04_Experiments" / "saved_models"
PROC_DIR = ROOT_DIR / "02_Processed_Datasets" / "batch_monitoring"

st.set_page_config(
    page_title="ModelGuard-AI | ML Failure Prediction",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(130, 140, 160, 0.25);
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-label { font-size: 12px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.6px; }
    .metric-value { font-size: 24px; font-weight: 700; margin-top: 4px; }
    .banner-normal {
        background: linear-gradient(135deg, rgba(46, 160, 67, 0.22), rgba(46, 160, 67, 0.06));
        border: 1px solid #2ea043; border-radius: 10px; padding: 16px; color: #2ea043;
        font-weight: 600; font-size: 20px; text-align: center; margin: 12px 0;
    }
    .banner-warning {
        background: linear-gradient(135deg, rgba(210, 153, 34, 0.22), rgba(210, 153, 34, 0.06));
        border: 1px solid #d29922; border-radius: 10px; padding: 16px; color: #d29922;
        font-weight: 600; font-size: 20px; text-align: center; margin: 12px 0;
    }
    .banner-danger {
        background: linear-gradient(135deg, rgba(248, 81, 73, 0.22), rgba(248, 81, 73, 0.06));
        border: 1px solid #f85149; border-radius: 10px; padding: 16px; color: #f85149;
        font-weight: 600; font-size: 20px; text-align: center; margin: 12px 0;
    }
</style>
""", unsafe_allow_html=True)


DATASET_LABELS = {
    "bike_sharing": "UCI Bike Sharing (Urban Mobility)",
    "beijing_pm25": "UCI Beijing PM2.5 (IoT Sensors)",
    "electricity_elec2": "NSW Electricity ELEC2 (Energy Grid)",
    "adult_income": "UCI Adult Census (Socio-Economic)",
}


@st.cache_resource
def load_dataset_and_models(dataset_key: str) -> Dict[str, Any]:
    ds: PreparedDataset = DATASET_LOADERS[dataset_key]()
    ds_mdl_dir = MDL_DIR / dataset_key
    primary_rf = joblib.load(ds_mdl_dir / "primary_rf.joblib") if (ds_mdl_dir / "primary_rf.joblib").exists() else None
    meta_pipe = joblib.load(ds_mdl_dir / "failure_meta_pipeline.joblib") if (ds_mdl_dir / "failure_meta_pipeline.joblib").exists() else None
    ref_q = fit_reference_quality_stats(ds.splits["train"]["X_raw"], ds.numerical_cols, ds.categorical_cols)
    dd = DistributionShiftDetector(ds.splits["train"]["X_raw"], ds.numerical_cols, ds.categorical_cols)
    val_ref = fit_validation_telemetry_ref(ds, primary_rf, ref_q, dd) if primary_rf is not None else None
    return {
        "ds": ds,
        "primary_rf": primary_rf,
        "meta_pipe": meta_pipe,
        "ref_q": ref_q,
        "dd": dd,
        "val_ref": val_ref,
    }


def load_table(filename: str) -> pd.DataFrame | None:
    p = TBL_DIR / filename
    return pd.read_csv(p) if p.exists() else None


def main() -> None:
    st.title("🛡️ ModelGuard-AI: Label-Free ML Model Failure Prediction")
    st.markdown(
        "**Predicting Machine Learning Model Failure Using Observable Data Quality, "
        "Distribution Shift, and Prediction Uncertainty**"
    )

    st.sidebar.header("⚙️ Control Panel")
    source_mode = st.sidebar.radio("Data Mode", ["Benchmark Datasets (4 Real Domains)", "Upload Custom CSV"])

    if source_mode == "Upload Custom CSV":
        uploaded = st.sidebar.file_uploader("Upload Tabular CSV", type=["csv"])
        if uploaded is not None:
            df_up = pd.read_csv(uploaded)
            profiler = DatasetProfiler(df_up)
            profile = profiler.generate_full_profile()
            rec_target, prob_type = profile["recommended_target"], profile["inferred_problem_type"]
            qa = DataQualityAnalyzer(df_up, target_col=rec_target, task_type="classification" if "classification" in prob_type else "regression")
            rep = qa.generate_quality_report()

            st.subheader("Custom CSV Quality & Schema Audit")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows", f"{profile['shape']['rows']:,}")
            c2.metric("Columns", profile["shape"]["cols"])
            c3.metric("Data Quality Score", f"{rep['data_quality_score']:.1f}/100")
            c4.metric("Missing Cells", profile["total_missing_cells"])
            st.write("**Inferred Target:**", rec_target, "| **Task:**", prob_type)
            if rep["warnings"]:
                for w in rep["warnings"]:
                    st.warning(w)
            st.dataframe(df_up.head(20), use_container_width=True)
            return
        st.info("Upload a CSV file in the sidebar to run schema & data quality auditing, or switch back to Benchmark Datasets.")
        return

    dataset_key = st.sidebar.selectbox(
        "Select Benchmark Dataset",
        list(DATASET_LABELS.keys()),
        format_func=lambda k: DATASET_LABELS[k],
    )
    failure_thresh_pct = st.sidebar.slider("Failure Threshold (Rel. Macro-F1 Drop %)", 5, 30, 15, step=1)

    bundle = load_dataset_and_models(dataset_key)
    ds: PreparedDataset = bundle["ds"]
    primary_rf = bundle["primary_rf"]
    meta_pipe = bundle["meta_pipe"]

    tabs = st.tabs([
        "📊 Datasets & Audit",
        "⚡ Primary Benchmarks",
        "🧪 Live Stress & Early Warning",
        "📈 Ablation & Literature Baselines",
        "🌍 LODO & Natural Streams",
    ])

    # ------------------------------------------------------------------
    # TAB 1: DATASETS & CLEANING AUDIT
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader(f"Dataset Overview: {ds.display_name}")
        df_sum = load_table("exp1_dataset_summary.csv")
        if df_sum is not None:
            st.dataframe(df_sum, use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        for col, skey, title in [
            (c1, "train", "Training Split"),
            (c2, "val", "Validation Split"),
            (c3, "test", "Clean Test Split"),
            (c4, "future", "Out-of-Time / Domain Future"),
        ]:
            s = ds.splits[skey]
            col.markdown(
                f"""<div class="metric-card">
                <div class="metric-label">{title}</div>
                <div class="metric-value">{s['rows']:,}</div>
                <div style="font-size:12px;color:#8b949e;">{s['label']}<br>Pos Rate: {s['pos_rate']*100:.1f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("### Cleaning & Leakage Audit")
        audit = ds.audit_report
        ca, cb = st.columns(2)
        with ca:
            st.write("**Dropped Leakage / Identifier Columns:**", audit["dropped_leakage_or_id_cols"])
            st.write("**Numerical Features:**", ds.numerical_cols)
            st.write("**Categorical Features:**", ds.categorical_cols)
        with cb:
            st.write("**Cleaning Actions Applied:**")
            for note in audit["cleaning_notes"]:
                st.markdown(f"- {note}")

    # ------------------------------------------------------------------
    # TAB 2: PRIMARY MODEL BENCHMARKS
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Primary Model Clean Test Benchmarks (4 Models × 4 Datasets)")
        df_prim = load_table("exp2_primary_benchmarks.csv")
        if df_prim is not None:
            st.dataframe(
                df_prim.drop(columns=["dataset_key"]).style.format({
                    "Accuracy": "{:.4f}", "Macro F1": "{:.4f}", "Binary F1": "{:.4f}",
                    "Precision": "{:.4f}", "Recall": "{:.4f}", "ROC-AUC": "{:.4f}",
                    "PR-AUC": "{:.4f}", "Brier Score": "{:.4f}", "ECE": "{:.4f}",
                }),
                use_container_width=True,
            )
        c1, c2 = st.columns(2)
        if (FIG_DIR / "fig1_primary_benchmarks.png").exists():
            c1.image(str(FIG_DIR / "fig1_primary_benchmarks.png"), use_container_width=True)
        if (FIG_DIR / "fig2_uncertainty_calibration.png").exists():
            c2.image(str(FIG_DIR / "fig2_uncertainty_calibration.png"), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: LIVE STRESS TESTING & LABEL-FREE EARLY WARNING
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader(f"Interactive Stress Simulator & Failure Detector ({ds.display_name})")
        st.caption("Adjust quality corruptions and distribution shifts below. Telemetry is measured strictly BEFORE imputation.")

        sc1, sc2, sc3 = st.columns(3)
        miss_rate = sc1.slider("Missingness Rate (%)", 0, 50, 15, step=5) / 100.0
        noise_scale = sc1.slider("Gaussian Noise (std units)", 0.0, 2.0, 0.0, step=0.1)
        out_rate = sc2.slider("Outlier Spike Rate (%)", 0, 25, 0, step=5) / 100.0
        cov_shift = sc2.slider("Covariate Shift (std units)", -2.5, 2.5, 0.0, step=0.25)
        cat_shift = sc3.slider("Categorical Shift Inflation (%)", 0, 60, 0, step=5) / 100.0

        if primary_rf is not None and meta_pipe is not None:
            ref_q = bundle["ref_q"]
            dd = bundle["dd"]
            val_ref = bundle["val_ref"]
            stress_eng = StressTestEngine(random_state=42)

            X_sim = ds.splits["test"]["X_raw"].copy()
            y_sim = ds.splits["test"]["y"].copy()

            if cov_shift != 0.0:
                X_sim, _ = stress_eng.apply_covariate_shift(X_sim, ds.numerical_cols, ref_q.num_stds, uniform_shift_std=cov_shift)
            if noise_scale > 0.0:
                X_sim, _ = stress_eng.apply_gaussian_noise(X_sim, ds.numerical_cols, ref_q.num_stds, noise_scale=noise_scale)
            if out_rate > 0.0:
                X_sim, _ = stress_eng.apply_outliers(X_sim, ds.numerical_cols, ref_q.num_stds, outlier_rate=out_rate)
            if cat_shift > 0.0:
                X_sim, _ = stress_eng.apply_categorical_shift(X_sim, ds.categorical_cols, inflation_rate=cat_shift)
            if miss_rate > 0.0:
                X_sim, _ = stress_eng.apply_missingness(X_sim, missing_rate=miss_rate)

            clean_preds = primary_rf.predict(ds.splits["test"]["X_proc"])
            clean_f1 = float(f1_score(y_sim, clean_preds, average="macro", zero_division=0))

            tel, probs_sim, preds_sim = extract_observable_telemetry_batch(
                X_sim, ds, primary_rf, ref_q, dd, val_ref
            )
            sim_f1 = float(f1_score(y_sim, preds_sim, average="macro", zero_division=0))
            rel_drop = ((clean_f1 - sim_f1) / max(clean_f1, 1e-9)) * 100.0
            fail_prob = float(meta_pipe.predict_proba(pd.DataFrame([tel])[ALL_META_FEATURES])[0, 1])

            if fail_prob < 0.35:
                st.markdown(f'<div class="banner-normal">🟢 NORMAL OPERATION — PREDICTED FAILURE RISK: {fail_prob*100:.1f}%</div>', unsafe_allow_html=True)
            elif fail_prob < 0.65:
                st.markdown(f'<div class="banner-warning">🟡 WARNING — PREDICTED FAILURE RISK: {fail_prob*100:.1f}%</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="banner-danger">🔴 HIGH RISK ALERT — PREDICTED FAILURE RISK: {fail_prob*100:.1f}%</div>', unsafe_allow_html=True)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Obs. Quality Score", f"{tel['obs_data_quality_score']*100:.1f}%")
            m2.metric("Mean PSI Drift", f"{tel['mean_psi']:.3f}")
            m3.metric("Mean Entropy", f"{tel['mean_entropy']:.3f}")
            m4.metric("Realized Macro-F1", f"{sim_f1:.4f}", delta=f"{sim_f1 - clean_f1:+.4f}")
            m5.metric("Ground-Truth Drop", f"{rel_drop:.1f}%", delta="FAILURE" if rel_drop >= failure_thresh_pct else "OK", delta_color="inverse")

            explainer = FailureExplainer(meta_pipe, ALL_META_FEATURES)
            exp_res = explainer.explain_batch(tel, fail_prob)
            ex1, ex2 = st.columns(2)
            with ex1:
                st.markdown("**3-Pillar Telemetry Attribution**")
                pcts = exp_res["group_percentages"]
                attr_df = pd.DataFrame({
                    "Pillar": ["Observable Data Quality", "Distribution Shift", "Prediction Uncertainty"],
                    "Contribution %": [pcts["data_quality_pct"], pcts["distribution_shift_pct"], pcts["prediction_uncertainty_pct"]],
                })
                st.bar_chart(attr_df.set_index("Pillar"))
            with ex2:
                st.markdown("**Feature-Level Drift Table (Current Batch vs. Train)**")
                st.dataframe(dd.get_feature_drift_table(X_sim), use_container_width=True)

        if (FIG_DIR / "fig3_stress_degradation_heatmap.png").exists():
            st.image(str(FIG_DIR / "fig3_stress_degradation_heatmap.png"), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: ABLATION & LITERATURE BASELINES
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Meta-Classifier Benchmarks, Feature Ablations & Literature Comparison")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Meta-Classifier Performance (StratifiedGroupKFold)**")
            df_m = load_table("exp5_meta_models_cv.csv")
            if df_m is not None:
                st.dataframe(df_m, use_container_width=True)
        with c2:
            st.markdown("**Feature Group Ablation (RQ3)**")
            df_ab = load_table("exp6_feature_ablation.csv")
            if df_ab is not None:
                st.dataframe(df_ab, use_container_width=True)

        st.markdown("**Head-to-Head Comparison vs. 5 Literature Baselines**")
        df_lit = load_table("exp7_literature_baselines.csv")
        if df_lit is not None:
            st.dataframe(df_lit, use_container_width=True)

        f1, f2 = st.columns(2)
        if (FIG_DIR / "fig4_meta_roc_pr_curves.png").exists():
            f1.image(str(FIG_DIR / "fig4_meta_roc_pr_curves.png"), use_container_width=True)
        if (FIG_DIR / "fig5_ablation_and_baselines.png").exists():
            f2.image(str(FIG_DIR / "fig5_ablation_and_baselines.png"), use_container_width=True)
        if (FIG_DIR / "fig6_feature_importance.png").exists():
            st.image(str(FIG_DIR / "fig6_feature_importance.png"), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 5: LODO & NATURAL STREAMS
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Cross-Domain Zero-Shot Transfer (LODO) & Natural Future Streams")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Leave-One-Dataset-Out (LODO) Transfer**")
            df_lodo = load_table("exp8_lodo_cross_domain.csv")
            if df_lodo is not None:
                st.dataframe(df_lodo, use_container_width=True)
        with c2:
            st.markdown("**Cross-Model Transfer (RF-Trained -> XGBoost / LogReg)**")
            df_cm = load_table("exp8_cross_model_transfer.csv")
            if df_cm is not None:
                st.dataframe(df_cm, use_container_width=True)

        st.markdown(f"**Natural Unmodified Future Stream Trajectory: {ds.display_name}**")
        df_nat_w = load_table(f"exp9_future_windows_{dataset_key}.csv")
        if df_nat_w is not None:
            fig, ax1 = plt.subplots(figsize=(11, 3.8))
            ax2 = ax1.twinx()
            ax1.plot(df_nat_w["window"], df_nat_w["pred_prob_indomain"] * 100.0, "r-o", ms=4, label="Predicted Failure Risk (%)")
            ax2.plot(df_nat_w["window"], df_nat_w["actual_macro_f1"], "b-s", ms=4, alpha=0.85, label="Realized Macro-F1")
            for fw in df_nat_w[df_nat_w["actual_failure"] == 1]["window"]:
                ax1.axvspan(fw - 0.4, fw + 0.4, color="red", alpha=0.14)
            ax1.axhline(50, color="gray", linestyle="--", lw=1)
            ax1.set_xlabel("Chronological / Subgroup Operational Batch")
            ax1.set_ylabel("Predicted Risk (%)", color="#c0392b")
            ax2.set_ylabel("Realized Macro-F1", color="#2980b9")
            ax1.set_ylim(-5, 105)
            plt.tight_layout()
            st.pyplot(fig)

        if (FIG_DIR / "fig8_natural_future_streams.png").exists():
            st.image(str(FIG_DIR / "fig8_natural_future_streams.png"), use_container_width=True)


if __name__ == "__main__":
    main()
