"""Generate 300-DPI IEEE publication-quality figures from experimental outputs.

Reads strictly from results/tables/ (never synthetic or hardcoded data) and emits
both PNG and PDF figures under results/figures/:
  1. fig1_architecture.{png,pdf}        - End-to-end label-free telemetry architecture
  2. fig2_roc_pr_mixed.{png,pdf}        - ROC & PR curves on Mixed Production Stream
  3. fig3_risk_coverage.{png,pdf}       - Selective classification Risk-Coverage curves
  4. fig4_ablation_and_stress.{png,pdf} - Pillar ablations & compound severity sweep
  5. fig5_treeshap_summary.{png,pdf}    - Multi-regime TreeSHAP pillar & beeswarm plots
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TABLES_DIR = PROJECT_ROOT / "05_Results" / "instance_telemetry_tables"
FIGURES_DIR = PROJECT_ROOT / "05_Results" / "instance_telemetry_figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)

DATASETS = ["Adult Income", "Beijing PM2.5", "Electricity ELEC2"]

METHOD_STYLES = {
    "Proposed Meta-XGB": {"color": "#005AB5", "ls": "-", "lw": 2.2},
    "Uncertainty-Only": {"color": "#DC3220", "ls": "--", "lw": 1.6},
    "Shift-Only": {"color": "#E69F00", "ls": "-.", "lw": 1.6},
    "MSP Baseline": {"color": "#4D4D4D", "ls": ":", "lw": 1.6},
}

FEATURE_LABELS = {
    "dq_missing_frac": "DQ: Missing Fraction",
    "dq_range_violation_frac": "DQ: Range Violation",
    "dq_max_abs_z": "DQ: Max |z|-Score",
    "dq_mean_abs_z": "DQ: Mean |z|-Score",
    "shift_mahalanobis": "Shift: Mahalanobis Dist.",
    "shift_knn_dist": "Shift: k-NN Dist.",
    "shift_iforest_anom": "Shift: iForest Anomaly",
    "shift_rare_cat_frac": "Shift: Rare Category",
    "unc_max_prob": "Unc: Max Softmax Prob.",
    "unc_entropy": "Unc: Shannon Entropy",
    "unc_margin": "Unc: Class Margin",
    "unc_logit_abs": "Unc: Logit Magnitude",
    "unc_ens_std": "Unc: Epistemic Ens. Std",
    "stab_local_flip_rate": "Stab: Local Flip Rate",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    """Save figure as high-res 300-DPI PNG and vector PDF."""
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_architecture() -> None:
    """Draw compact IEEE block diagram of the 14-signal multi-pillar pipeline."""
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.1",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.35,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=7.4, color="#222222")

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#333333", lw=1.2),
        )

    box(2, 14, 15, 10, "Raw Unlabeled\nInstance x_i", "Pre-imputation +\nEncoded features", "#F4F6F8", "#555555")

    box(23, 27.5, 25, 7.8, "Pillar 1: Data Quality (4)", "Missingness, Range violation,\nMax |z|, Mean |z| (on raw x_i)", "#E8F4F8", "#0072B2")
    box(23, 18.2, 25, 7.8, "Pillar 2: Shift Distance (4)", "Mahalanobis, k-NN distance,\niForest anomaly, Rare category", "#FFF3E0", "#D55E00")
    box(23, 9.0, 25, 7.8, "Pillar 3: Uncertainty (5)", "MSP, Shannon entropy, Margin,\nLogit |z|, Epistemic ens. std", "#EDE7F6", "#6A1B9A")
    box(23, 0.8, 25, 6.7, "Stability Indicator (1)", "Local Gaussian perturbation flip rate", "#E8F5E9", "#009E73")

    box(54, 13.5, 19, 11, "14-Signal Telemetry\nMeta-Predictor", "Meta-XGBoost trained\non disjoint meta_train\n(Explainable TreeSHAP)", "#E3F2FD", "#005AB5")

    box(79, 14, 19, 10, "Calibrated Failure\nRisk P(y_hat != y)", "Selective Abstention /\nHuman Audit Queue", "#FFEBEE", "#B71C1C")

    for py in [31.4, 22.1, 12.9, 4.1]:
        arrow(17.7, 19.0, 22.3, py)
        arrow(48.7, py, 53.3, 19.0)
    arrow(73.7, 19.0, 78.3, 19.0)

    ax.set_title("Proactive Instance-Level Tabular Failure Prediction Architecture (100% Label-Free at Test Time)", fontweight="bold", pad=8)
    save_fig(fig, "fig1_architecture")


def plot_roc_pr_mixed(payload: Dict) -> None:
    """Plot 2x3 ROC and PR curves on Mixed Production Stream."""
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.4), sharex=False, sharey=False)
    for col, ds in enumerate(DATASETS):
        curves = payload["roc_pr_rc"][ds]["Mixed Stream"]
        ax_roc = axes[0, col]
        ax_pr = axes[1, col]

        for m_name, style in METHOD_STYLES.items():
            d = curves[m_name]
            ax_roc.plot(
                d["fpr"],
                d["tpr"],
                label=f"{m_name} ({d['auroc']:.3f})",
                color=style["color"],
                linestyle=style["ls"],
                linewidth=style["lw"],
            )
            ax_pr.plot(
                d["recall"],
                d["precision"],
                label=f"{m_name} ({d['pr_auc']:.3f})",
                color=style["color"],
                linestyle=style["ls"],
                linewidth=style["lw"],
            )

        ax_roc.plot([0, 1], [0, 1], color="#AAAAAA", linestyle="--", linewidth=0.9)
        ax_roc.set_title(ds, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        if col == 0:
            ax_roc.set_ylabel("True Positive Rate\n(ROC Curves)")
        ax_roc.grid(alpha=0.25, linestyle="--")
        ax_roc.legend(loc="lower right", frameon=True, framealpha=0.92)

        ax_pr.set_xlabel("Recall (Detected Failures)")
        if col == 0:
            ax_pr.set_ylabel("Precision\n(PR Curves)")
        ax_pr.grid(alpha=0.25, linestyle="--")
        ax_pr.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.suptitle("Failure Detection ROC and Precision-Recall Curves on Mixed Production Stream", fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig2_roc_pr_mixed")


def plot_risk_coverage(payload: Dict) -> None:
    """Plot 1x3 selective classification Risk-Coverage curves on Mixed Stream."""
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=False)
    for col, ds in enumerate(DATASETS):
        ax = axes[col]
        curves = payload["roc_pr_rc"][ds]["Mixed Stream"]
        for m_name, style in METHOD_STYLES.items():
            d = curves[m_name]
            ax.plot(
                np.asarray(d["cov"]) * 100.0,
                np.asarray(d["risk"]) * 100.0,
                label=f"{m_name} (AURC={d['aurc']:.3f})",
                color=style["color"],
                linestyle=style["ls"],
                linewidth=style["lw"],
            )
        ax.axvline(80.0, color="#888888", linestyle="--", linewidth=0.9)
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo, y_lo + 1.22 * (y_hi - y_lo))
        ax.text(80.8, y_lo + 0.05 * (y_hi - y_lo), "80% Cov.", fontsize=7.5, color="#555555")
        ax.set_title(ds, fontweight="bold")
        ax.set_xlabel("Retained Coverage (%)")
        if col == 0:
            ax.set_ylabel("Selective Risk / Error Rate (%)")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    fig.suptitle("Selective Classification Risk-Coverage Tradeoff (Mixed Stream)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig3_risk_coverage")


def plot_ablation_and_stress(abl_df: pd.DataFrame, sev_df: pd.DataFrame) -> None:
    """Plot pillar ablations on Mixed Stream and Compound Corruption Severity Sweep."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Feature Pillar Ablation AUROC on Mixed Stream
    order = [
        "Quality-Only",
        "Shift-Only",
        "Uncertainty-Only",
        "Quality+Shift",
        "Uncertainty+Shift",
        "3-Pillars (No Stability)",
        "Full Multi-Signal (Proposed)",
    ]
    short_labels = [
        "Quality\nOnly",
        "Shift\nOnly",
        "Uncert.\nOnly",
        "Quality+\nShift",
        "Uncert.+\nShift",
        "3 Pillars",
        "Full\n(+Flip)",
    ]
    sub = abl_df[abl_df["regime"] == "Mixed Stream"].copy()
    x = np.arange(len(order))
    width = 0.25
    ds_colors = ["#0072B2", "#E69F00", "#009E73"]
    for i, ds in enumerate(DATASETS):
        vals = [float(sub[(sub["dataset"] == ds) & (sub["ablation"] == a)]["auroc"].iloc[0]) for a in order]
        ax1.bar(x + (i - 1) * width, vals, width, label=ds, color=ds_colors[i], edgecolor="#222222", linewidth=0.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.0)
    ax1.set_ylim(0.50, 1.00)
    ax1.set_ylabel("Failure Detection AUROC")
    ax1.set_title("(a) Telemetry Pillar Ablation (Mixed Stream)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.6, frameon=True, framealpha=0.95)

    # Panel B: Severity Sweep Meta-XGB vs MSP AUROC across datasets
    for i, ds in enumerate(DATASETS):
        dsub = sev_df[sev_df["dataset"] == ds].sort_values("severity")
        ax2.plot(
            dsub["severity"],
            dsub["meta_xgb_auroc"],
            marker="o",
            markersize=4.5,
            color=ds_colors[i],
            linestyle="-",
            linewidth=2.0,
            label=f"{ds} (Meta-XGB)",
        )
        ax2.plot(
            dsub["severity"],
            dsub["msp_auroc"],
            marker="x",
            markersize=4.5,
            color=ds_colors[i],
            linestyle="--",
            linewidth=1.3,
            alpha=0.80,
            label=f"{ds} (MSP)",
        )

    ax2.set_xlabel("Compound Corruption Severity Multiplier")
    ax2.set_ylabel("Failure Detection AUROC")
    ax2.set_ylim(0.50, 1.00)
    ax2.set_title("(b) Robustness Across Corruption Severity", fontweight="bold")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, fontsize=7.0, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "fig4_ablation_and_stress")


def plot_treeshap_summary(shap_df: pd.DataFrame, payload: Dict) -> None:
    """Plot regime-adaptive TreeSHAP pillar breakdown and Adult/ELEC2 feature impacts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Mean Pillar Contribution (%) across regimes (averaged across 3 datasets)
    regimes = ["Clean", "Compound", "Natural Shift"]
    pillars = ["Uncertainty", "Quality", "Shift", "Stability"]
    p_colors = {"Uncertainty": "#6A1B9A", "Quality": "#0072B2", "Shift": "#D55E00", "Stability": "#009E73"}

    agg = (
        shap_df.groupby(["dataset", "regime", "pillar"], as_index=False)["pct_contribution"]
        .sum()
        .groupby(["regime", "pillar"], as_index=False)["pct_contribution"]
        .mean()
    )

    bottoms = np.zeros(len(regimes))
    x = np.arange(len(regimes))
    for p in pillars:
        vals = np.array([float(agg[(agg["regime"] == r) & (agg["pillar"] == p)]["pct_contribution"].iloc[0]) for r in regimes])
        ax1.bar(x, vals, width=0.52, bottom=bottoms, label=p, color=p_colors[p], edgecolor="white", linewidth=0.8)
        for xi, v, b in zip(x, vals, bottoms):
            if v >= 5.0:
                ax1.text(xi, b + v / 2.0, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        bottoms += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=9.0)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Mean |TreeSHAP| Attribution Share (%)")
    ax1.set_title("(a) Regime-Adaptive Pillar Attribution (3-Dataset Avg.)", fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)

    # Panel B: Exact TreeSHAP beeswarm on Beijing PM2.5 Natural Shift + Compound blend (1000+ points)
    # Blend Clean + Compound + Natural Shift equally from Beijing PM2.5 so all pillars appear cleanly
    parts_X = []
    parts_S = []
    feat_names: List[str] = []
    for reg in ["Clean", "Compound", "Natural Shift"]:
        d = payload["shap"][f"Beijing PM2.5::{reg}"]
        feat_names = d["features"]
        X_arr = np.asarray(d["X_values"], dtype=np.float64)
        S_arr = np.asarray(d["shap_values"], dtype=np.float64)
        parts_X.append(X_arr[:350])
        parts_S.append(S_arr[:350])
    X_blend = np.vstack(parts_X)
    S_blend = np.vstack(parts_S)

    mean_abs = np.mean(np.abs(S_blend), axis=0)
    top_k = np.argsort(mean_abs)[-10:]  # Ascending order so top is highest

    rng = np.random.default_rng(42)
    cmap = plt.get_cmap("coolwarm")

    for row_idx, f_idx in enumerate(top_k):
        vals = X_blend[:, f_idx]
        lo, hi = np.percentile(vals, [5, 95])
        norm_v = np.clip((vals - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
        shaps = S_blend[:, f_idx]
        jitter = rng.uniform(-0.22, 0.22, size=len(shaps))
        ax2.scatter(
            shaps,
            np.full_like(shaps, row_idx, dtype=np.float64) + jitter,
            c=norm_v,
            cmap=cmap,
            s=8,
            alpha=0.65,
            edgecolors="none",
        )

    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax2.set_yticks(np.arange(len(top_k)))
    ax2.set_yticklabels([FEATURE_LABELS.get(feat_names[i], feat_names[i]) for i in top_k], fontsize=8.2)
    ax2.set_xlabel("Exact TreeSHAP Impact on Log-Odds P(Failure)")
    ax2.set_title("(b) Instance-Level TreeSHAP Beeswarm (Beijing PM2.5)", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.032, pad=0.02)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature Value", fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig5_treeshap_summary")


def main() -> None:
    """Load tabular result artifacts and write all 5 IEEE publication figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    abl_df = pd.read_csv(TABLES_DIR / "ablation_results.csv")
    sev_df = pd.read_csv(TABLES_DIR / "severity_sweep.csv")
    shap_df = pd.read_csv(TABLES_DIR / "treeshap_summary.csv")
    with open(TABLES_DIR / "plot_payload.json", "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    plot_architecture()
    plot_roc_pr_mixed(payload)
    plot_risk_coverage(payload)
    plot_ablation_and_stress(abl_df, sev_df)
    plot_treeshap_summary(shap_df, payload)
    print(f"Generated all 5 figures (PNG + PDF) in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
