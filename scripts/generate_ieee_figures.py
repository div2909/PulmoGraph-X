import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ct_loader import load_patch_and_mask
from src.explainability.gradcam import NoduleGradCAM, overlay_heatmap_on_ct
from src.explainability.graph_attention import extract_top_k_gat_neighbors
from src.explainability.shap_explainer import RadiomicsSHAPExplainer
from src.explainability.uncertainty import compute_risk_coverage_curve
from src.models.pulmograph_x import PulmoGraphX
from src.training.train import load_split_tensors
from src.utils.disagreement import enrich_with_annotator_disagreement
from src.utils.metrics import compute_ece
from src.utils.seed import get_device, seed_everything

# Publication-grade IEEE formatting (Times New Roman serif, crisp lines)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save_ieee_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {out_dir / (stem + '.png')} (+ .pdf)")


def parse_mean_std(val) -> Tuple[float, float]:
    s = str(val)
    if "±" in s:
        a, b = s.split("±")
        return float(a.strip()), float(b.strip())
    return float(s), 0.0


def draw_box(ax, x, y, w, h, text, fc="#ffffff", ec="#222222", lw=1.2, fontsize=10):
    rect = patches.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
    ax.add_patch(rect)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fontsize, zorder=3)


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.2, mutation_scale=11),
        zorder=4,
    )


# ------------------------------------------------------------------
# Figure 1: Overall PulmoGraph-X methodology (clean flat architecture)
# ------------------------------------------------------------------
def generate_fig1_methodology(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 4.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    # Input stage
    draw_box(ax, 0.2, 1.8, 1.7, 1.1, "LIDC-IDRI CT scan\n2.5D patch (3x64x64)\n& consensus ROI mask", fc="#f4f6f9")

    # Dual modality encoders
    draw_box(ax, 2.4, 2.9, 2.0, 1.1, "Visual encoder\nResNet-18 backbone\n(128-d embedding)", fc="#eef4fb")
    draw_box(ax, 2.4, 0.7, 2.0, 1.1, "Radiomics pipeline\nPyRadiomics + train-only\nL1/RF selection (24-d)", fc="#eef7f1")

    # Gated residual fusion
    draw_box(ax, 4.9, 1.8, 1.7, 1.1, "Gated residual\nfusion module\n(128-d node state)", fc="#fdf6ec")

    # Inductive reference bank (below)
    draw_box(ax, 6.9, 0.3, 2.4, 1.0, "Frozen training reference bank\nNode states + radiomics + visual\n+ agreement weight a_j = 1/(1+std)", fc="#f5f5f5")

    # Multi-relational GATv2
    draw_box(ax, 7.0, 1.8, 2.2, 1.2, "Multi-relational inductive\nGATv2 (3-channel edges)\n[sim_rad, sim_vis, a_j]\n+ residual skip blend", fc="#f3eef9")

    # Outputs (right column)
    draw_box(ax, 9.7, 3.2, 2.3, 1.0, "Calibrated binary head\nTemp. scaling + MC-Dropout\nSelective triage & entropy", fc="#fdeeee")
    draw_box(ax, 9.7, 1.8, 2.3, 1.0, "Monotonic CORAL head\nOrdinal 1-5 malignancy\nprobabilities & score", fc="#fdeeee")
    draw_box(ax, 9.7, 0.4, 2.3, 1.0, "Multimodal explainability\nGrad-CAM++ saliency\nSHAP + GAT ego-network", fc="#f4f6f9")

    # Arrows
    draw_arrow(ax, 1.9, 2.55, 2.4, 3.45)
    draw_arrow(ax, 1.9, 2.15, 2.4, 1.25)
    draw_arrow(ax, 4.4, 3.45, 4.9, 2.55)
    draw_arrow(ax, 4.4, 1.25, 4.9, 2.15)
    draw_arrow(ax, 6.6, 2.35, 7.0, 2.35)
    draw_arrow(ax, 8.1, 1.3, 8.1, 1.8)
    draw_arrow(ax, 9.2, 2.65, 9.7, 3.7)
    draw_arrow(ax, 9.2, 2.35, 9.7, 2.3)
    draw_arrow(ax, 9.2, 2.05, 9.7, 0.9)

    ax.set_title("PulmoGraph-X end-to-end architecture for inductive pulmonary nodule triage", fontsize=12, fontweight="bold", pad=8)
    save_ieee_fig(fig, out_dir, "fig01_pulmographx_methodology")


# ------------------------------------------------------------------
# Figure 2: Annotation disagreement visualization
# ------------------------------------------------------------------
def generate_fig2_disagreement(oof_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Panel A: Radiologist disagreement (std) by rounded consensus grade 1..5
    grades = sorted(oof_df["ordinal_label"].dropna().astype(int).unique())
    box_data = [oof_df.loc[oof_df["ordinal_label"] == g, "annotator_std"].values for g in grades]
    bp = axes[0].boxplot(box_data, patch_artist=True, widths=0.55, medianprops=dict(color="#111111", lw=1.4))
    palette = ["#4c72b0", "#55a868", "#dd8452", "#c44e52", "#8172b3"]
    for patch, col in zip(bp["boxes"], palette[: len(grades)]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[0].set_xticks(range(1, len(grades) + 1))
    axes[0].set_xticklabels([f"Grade {g + 1}" for g in grades])
    axes[0].set_ylabel("Radiologist malignancy rating std ($\\sigma$)")
    axes[0].set_xlabel("LIDC-IDRI consensus malignancy grade")
    axes[0].set_title("(a) Inter-radiologist disagreement by grade")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Human disagreement vs. PulmoGraph-X predictive entropy
    x = oof_df["annotator_std"].to_numpy(dtype=float)
    y = oof_df["predictive_entropy"].to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    rho, pval = spearmanr(x[valid], y[valid]) if valid.sum() > 3 else (np.nan, np.nan)

    c_vals = np.where(oof_df["label"].values == 1, "#c44e52", "#4c72b0")
    axes[1].scatter(x[valid], y[valid], c=c_vals[valid], alpha=0.55, s=26, edgecolors="white", linewidths=0.4)

    # Binned mean trend line
    bins = np.linspace(0.0, max(float(np.nanmax(x)), 1.0), 6)
    bin_centers, bin_means = [], []
    for i in range(len(bins) - 1):
        m = valid & (x >= bins[i]) & (x <= bins[i + 1])
        if m.sum() >= 3:
            bin_centers.append(float(np.mean(x[m])))
            bin_means.append(float(np.mean(y[m])))
    if len(bin_centers) >= 2:
        axes[1].plot(bin_centers, bin_means, color="#111111", marker="o", lw=2.0, label="Binned mean trend")

    axes[1].set_xlabel("Inter-radiologist rating std ($\\sigma$)")
    axes[1].set_ylabel("PulmoGraph-X normalized predictive entropy")
    axes[1].set_title(f"(b) Model uncertainty vs. radiologist disagreement ($\\rho$={rho:.2f}, p={pval:.3g})")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    plt.tight_layout()
    save_ieee_fig(fig, out_dir, "fig02_annotation_disagreement")


# ------------------------------------------------------------------
# Figure 3: Multi-relational graph construction
# ------------------------------------------------------------------
def generate_fig3_multirelational_graph(edge_attr_np: np.ndarray, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Clean flat block schematic of 3-channel edge vector
    ax = axes[0]
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    draw_box(ax, 0.2, 2.7, 1.7, 0.9, "Unseen query\nnodule $i$\n(radiomics + CNN)", fc="#fdf6ec")
    draw_box(ax, 0.2, 0.6, 1.7, 0.9, "Frozen training\nreference bank $j$\n(top-$k$ neighbors)", fc="#eef4fb")

    draw_box(ax, 2.4, 3.0, 1.7, 0.75, "Relation 1: Radiomics\n$s_{ij}^{\\mathrm{rad}} = \\frac{1+\\cos(r_i,r_j)}{2}$", fc="#eef7f1", fontsize=9)
    draw_box(ax, 2.4, 1.75, 1.7, 0.75, "Relation 2: Visual\n$s_{ij}^{\\mathrm{vis}} = \\frac{1+\\cos(v_i,v_j)}{2}$", fc="#eef4fb", fontsize=9)
    draw_box(ax, 2.4, 0.5, 1.7, 0.75, "Relation 3: Agreement\n$a_j = 1 / (1 + \\sigma_j)$", fc="#fdeeee", fontsize=9)

    draw_box(ax, 4.5, 1.55, 1.55, 1.15, "Edge feature\n$e_{ij} \\in \\mathbb{R}^3$\nGATv2 edge\nconditioning", fc="#f3eef9", fontsize=9.5)

    draw_arrow(ax, 1.9, 3.15, 2.4, 3.35)
    draw_arrow(ax, 1.9, 2.95, 2.4, 2.15)
    draw_arrow(ax, 1.9, 1.25, 2.4, 3.25)
    draw_arrow(ax, 1.9, 1.05, 2.4, 2.05)
    draw_arrow(ax, 1.9, 0.85, 2.4, 0.85)
    draw_arrow(ax, 4.1, 3.35, 4.5, 2.35)
    draw_arrow(ax, 4.1, 2.12, 4.5, 2.12)
    draw_arrow(ax, 4.1, 0.88, 4.5, 1.90)
    ax.set_title("(a) Inductive 3-relation edge construction (zero test leakage)", fontweight="bold")

    # Panel B: Empirical edge-channel distributions on unseen test queries
    ax2 = axes[1]
    if edge_attr_np.ndim == 2 and edge_attr_np.shape[1] >= 3 and len(edge_attr_np) > 0:
        data_cols = [edge_attr_np[:, 0], edge_attr_np[:, 1], edge_attr_np[:, 2]]
    else:
        v = edge_attr_np.reshape(-1)
        data_cols = [v, v, np.ones_like(v)]

    bp = ax2.boxplot(data_cols, patch_artist=True, widths=0.5, medianprops=dict(color="#111111", lw=1.4))
    for p, col in zip(bp["boxes"], ["#55a868", "#4c72b0", "#c44e52"]):
        p.set_facecolor(col)
        p.set_alpha(0.75)
    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels(["Radiomics\nsimilarity", "Visual\nsimilarity", "Ref. annotator\nagreement"])
    ax2.set_ylabel("Edge attribute value [0, 1]")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("(b) Empirical test-query edge channel distributions", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    save_ieee_fig(fig, out_dir, "fig03_multirelational_graph")


# ------------------------------------------------------------------
# Figure 4: Disagreement-aware attention visualization
# ------------------------------------------------------------------
def generate_fig4_disagreement_attention(
    all_edges_df: pd.DataFrame,
    ego_target_id: str,
    ego_prob: float,
    ego_nb_df: pd.DataFrame,
    ego_self_attn: float,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))

    # Panel A: Learned GAT attention vs. reference neighbor agreement weight
    ax = axes[0]
    agr = all_edges_df["source_agreement"].to_numpy(dtype=float)
    att = all_edges_df["gat_attention"].to_numpy(dtype=float)
    high_mask = agr >= 0.65
    low_mask = ~high_mask

    ax.scatter(agr[high_mask], att[high_mask], color="#2b7bba", alpha=0.65, s=30, label="High-agreement ref ($a_j \\geq 0.65$)")
    if low_mask.any():
        ax.scatter(agr[low_mask], att[low_mask], color="#d9534f", alpha=0.65, s=30, marker="^", label="Disputed ref ($a_j < 0.65$)")
    if len(agr) >= 4 and np.std(agr) > 1e-6:
        z = np.polyfit(agr, att, 1)
        xs = np.linspace(agr.min(), agr.max(), 50)
        ax.plot(xs, np.polyval(z, xs), color="#111111", linestyle="--", lw=1.6, label="Linear trend")
        rho, _ = spearmanr(agr, att)
        ax.set_title(f"(a) GATv2 attention vs. reference agreement ($\\rho$={rho:.2f})", fontweight="bold")
    else:
        ax.set_title("(a) GATv2 attention vs. reference agreement", fontweight="bold")

    ax.set_xlabel("Reference neighbor agreement weight $a_j = 1 / (1 + \\sigma_j)$")
    ax.set_ylabel("Learned GATv2 attention weight ($\\alpha_{ij}$)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best")

    # Panel B: Radial inductive GATv2 ego-network for representative test nodule
    ax2 = axes[1]
    ax2.set_aspect("equal")
    ax2.axis("off")
    n = len(ego_nb_df)
    if n > 0:
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) + np.pi / 6.0
        max_a = max(float(ego_nb_df["gat_attention"].max()), 1e-4)
        for angle, (_, r) in zip(angles, ego_nb_df.iterrows()):
            x, y = np.cos(angle), np.sin(angle)
            lw = 1.0 + 4.5 * (float(r["gat_attention"]) / max_a)
            ax2.plot([0, x], [0, y], color="#4a6fa5", lw=lw, alpha=0.75, zorder=1)
            ax2.text(
                0.52 * x,
                0.52 * y,
                f"$\\alpha$={r['gat_attention']:.2f}\n$a_j$={r['source_agreement']:.2f}",
                fontsize=7.5,
                ha="center",
                va="center",
                bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="#cccccc", alpha=0.92),
                zorder=3,
            )
            col = "#c44e52" if r["true_label"] == 1 else "#4c72b0"
            ax2.scatter([x], [y], s=580, color=col, edgecolors="#111111", lw=1.1, zorder=4)
            lbl = "Mal" if r["true_label"] == 1 else "Ben"
            ax2.text(x * 1.30, y * 1.30, f"{r['nodule_id']}\n({lbl})", fontsize=8, ha="center", va="center")

    ax2.scatter([0], [0], s=880, color="#dd8452", edgecolors="#111111", lw=1.6, zorder=5)
    ax2.text(0, 0, f"Query\n{ego_target_id}\nP={ego_prob:.2f}\nself={ego_self_attn:.2f}", fontsize=7.5, ha="center", va="center", fontweight="bold", zorder=6)
    ax2.set_xlim(-1.65, 1.65)
    ax2.set_ylim(-1.60, 1.60)
    ax2.set_title("(b) Inductive GATv2 ego-network (red=mal, blue=ben)", fontweight="bold")

    plt.tight_layout()
    save_ieee_fig(fig, out_dir, "fig04_disagreement_aware_attention")


# ------------------------------------------------------------------
# Figure 5: Ordinal prediction probability plot (Grades 1..5)
# ------------------------------------------------------------------
def generate_fig5_ordinal_probabilities(oof_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # Panel A: Mean predicted 1-5 probability profile per true consensus grade
    p_cols = [f"ordinal_p{k}" for k in range(1, 6)]
    grades = [0, 1, 2, 3, 4]
    x = np.arange(1, 6)
    colors = ["#4c72b0", "#55a868", "#dd8452", "#c44e52", "#8172b3"]

    for g, col in zip(grades, colors):
        sub = oof_df[oof_df["ordinal_label"] == g]
        if sub.empty:
            continue
        mean_profile = sub[p_cols].mean(axis=0).to_numpy()
        axes[0].plot(x, mean_profile, marker="o", lw=2.0, color=col, label=f"True Grade {g + 1} (n={len(sub)})")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["1\n(Highly\nBenign)", "2\n(Mod.\nBenign)", "3\n(Indet.)", "4\n(Mod.\nSusp.)", "5\n(Highly\nSusp.)"])
    axes[0].set_ylabel("Mean predicted ordinal probability")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_title("(a) Mean CORAL ordinal probability profiles by true grade", fontweight="bold")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5)

    # Panel B: Predicted expected rating vs. true LIDC consensus rating
    true_r = pd.to_numeric(oof_df["malignancy_rating"], errors="coerce").to_numpy()
    pred_r = pd.to_numeric(oof_df["expected_rating"], errors="coerce").to_numpy()
    valid = np.isfinite(true_r) & np.isfinite(pred_r)
    mae = float(np.mean(np.abs(true_r[valid] - pred_r[valid])))
    rho, _ = spearmanr(true_r[valid], pred_r[valid])

    axes[1].scatter(true_r[valid], pred_r[valid], alpha=0.50, s=26, color="#4c72b0", edgecolors="white", lw=0.4)
    axes[1].plot([1.0, 5.0], [1.0, 5.0], linestyle="--", color="#111111", lw=1.3, label="Ideal calibration")
    axes[1].set_xlim(0.8, 5.2)
    axes[1].set_ylim(0.8, 5.2)
    axes[1].set_xlabel("True LIDC-IDRI consensus malignancy rating (1-5)")
    axes[1].set_ylabel("Predicted expected malignancy rating $\\hat{r}$")
    axes[1].set_title(f"(b) Ordinal score alignment (MAE={mae:.2f}, $\\rho$={rho:.2f})", fontweight="bold")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    plt.tight_layout()
    save_ieee_fig(fig, out_dir, "fig05_ordinal_probability_plot")


# ------------------------------------------------------------------
# Figure 6: Normalized Confusion Matrices (5x5 Ordinal + 2x2 Binary)
# ------------------------------------------------------------------
def generate_fig6_confusion_matrices(oof_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    # Panel A: 5x5 Normalized Ordinal Confusion Matrix (matching reference style)
    cm5 = confusion_matrix(oof_df["ordinal_label"], oof_df["ordinal_pred_class"], labels=[0, 1, 2, 3, 4])
    row_sums5 = np.maximum(cm5.sum(axis=1, keepdims=True), 1)
    cm5_norm = cm5 / row_sums5

    im0 = axes[0].imshow(cm5_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(5):
        for j in range(5):
            val = cm5_norm[i, j]
            txt_col = "white" if val > 0.50 else "#111111"
            axes[0].text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=9.5)
    axes[0].set_xticks(range(5))
    axes[0].set_yticks(range(5))
    axes[0].set_xticklabels(["1", "2", "3", "4", "5"])
    axes[0].set_yticklabels(["1", "2", "3", "4", "5"])
    axes[0].set_xlabel("Predicted ordinal grade")
    axes[0].set_ylabel("True consensus grade")
    axes[0].set_title("(a) 5-class ordinal normalized confusion matrix", fontweight="bold")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel B: 2x2 Normalized Binary Triage Confusion Matrix
    cm2 = confusion_matrix(oof_df["label"], oof_df["pred_label"], labels=[0, 1])
    cm2_norm = cm2 / np.maximum(cm2.sum(axis=1, keepdims=True), 1)

    im1 = axes[1].imshow(cm2_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(2):
        for j in range(2):
            val = cm2_norm[i, j]
            cnt = cm2[i, j]
            txt_col = "white" if val > 0.50 else "#111111"
            axes[1].text(j, i, f"{val:.2f}\n(n={cnt})", ha="center", va="center", color=txt_col, fontsize=10.5)
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Benign (0)", "Malignant (1)"])
    axes[1].set_yticklabels(["Benign (0)", "Malignant (1)"])
    axes[1].set_xlabel("Predicted triage label")
    axes[1].set_ylabel("True binary label")
    axes[1].set_title("(b) Binary triage normalized confusion matrix (5-fold OOF)", fontweight="bold")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    save_ieee_fig(fig, out_dir, "fig06_confusion_matrix")


# ------------------------------------------------------------------
# Helper for Grouped Bar Charts (Figures 7 & 8 — matching guide style)
# ------------------------------------------------------------------
def _plot_grouped_bars(df_sub: pd.DataFrame, x_labels, title: str, out_dir: Path, stem: str) -> None:
    metrics = [
        ("ROC-AUC (5-fold)", "AUC", "#4c72b0"),
        ("Prec (5-fold)", "Precision", "#2e8b57"),
        ("Rec (5-fold)", "Recall", "#c44e52"),
        ("F1 (5-fold)", "F1-score", "#8172b3"),
    ]
    n_groups = len(df_sub)
    x = np.arange(n_groups)
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    min_val = 1.0
    for idx, (col, label, color) in enumerate(metrics):
        means = [parse_mean_std(v)[0] for v in df_sub[col]]
        min_val = min(min_val, min(means))
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, means, width=width * 0.92, label=label, color=color, edgecolor="none")
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2.0, m + 0.008, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)

    y_low = max(0.0, np.floor((min_val - 0.08) * 20) / 20.0)
    ax.set_ylim(y_low, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("5-fold CV score")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, edgecolor="#cccccc")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    save_ieee_fig(fig, out_dir, stem)


def generate_fig7_model_comparison(cv_df: pd.DataFrame, out_dir: Path) -> None:
    order = [
        ("Proposed PulmoGraph-X (hybrid_gat)", "PulmoGraph-X\n(Proposed)"),
        ("Baseline: XGBoost", "XGBoost"),
        ("Baseline: Random Forest", "Random\nForest"),
        ("Baseline: SVM", "RBF-SVM"),
        ("Baseline: RGGA-Net-inspired", "RGGA-Net\nBaseline"),
    ]
    rows, labels = [], []
    for key, lbl in order:
        m = cv_df[cv_df["Model"] == key]
        if not m.empty:
            rows.append(m.iloc[0])
            labels.append(lbl)
    if rows:
        _plot_grouped_bars(
            pd.DataFrame(rows),
            labels,
            "Comparative 5-fold patient-grouped CV performance",
            out_dir,
            "fig07_model_comparison",
        )


def generate_fig8_ablation_study(cv_df: pd.DataFrame, out_dir: Path) -> None:
    order = [
        ("Proposed PulmoGraph-X (hybrid_gat)", "All\n(Hybrid GAT)"),
        ("Ablation: cnn_radiomics", "w/o GAT\n(Fusion only)"),
        ("Ablation: radiomics_only", "w/o CNN\n(Radiomics)"),
        ("Ablation: cnn_gat", "w/o Radiomics\n(Visual GAT)"),
        ("Ablation: cnn_only", "CNN only\n(ResNet-18)"),
    ]
    rows, labels = [], []
    for key, lbl in order:
        m = cv_df[cv_df["Model"] == key]
        if not m.empty:
            rows.append(m.iloc[0])
            labels.append(lbl)
    if rows:
        _plot_grouped_bars(
            pd.DataFrame(rows),
            labels,
            "Controlled architectural ablation study (5-fold patient-grouped CV)",
            out_dir,
            "fig08_ablation_study",
        )


# ------------------------------------------------------------------
# Figure 9: Calibration & Aleatoric/Epistemic Uncertainty + Selective Triage
# ------------------------------------------------------------------
def generate_fig9_calibration_and_uncertainty(oof_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    y = oof_df["label"].to_numpy(dtype=np.int64)
    p_raw = oof_df["raw_prob_malignant"].to_numpy(dtype=float) if "raw_prob_malignant" in oof_df.columns else oof_df["prob_malignant"].to_numpy(dtype=float)
    p_cal = oof_df["prob_malignant"].to_numpy(dtype=float)

    # Panel A: Reliability Calibration Diagram (Before vs. After Temperature Scaling)
    def reliability_bins(probs, y_true, n_bins=8):
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bx, by = [], []
        for i in range(n_bins):
            m = (probs >= edges[i]) & (probs <= edges[i + 1] if i == n_bins - 1 else probs < edges[i + 1])
            if m.sum() > 0:
                bx.append(float(np.mean(probs[m])))
                by.append(float(np.mean(y_true[m])))
        return bx, by

    ece_raw = compute_ece(y, p_raw)
    ece_cal = compute_ece(y, p_cal)
    rx, ry = reliability_bins(p_raw, y)
    cx, cy = reliability_bins(p_cal, y)

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#555555", lw=1.2, label="Perfect calibration")
    axes[0].plot(rx, ry, marker="s", lw=1.7, color="#dd8452", alpha=0.85, label=f"Uncalibrated (ECE={ece_raw:.3f})")
    axes[0].plot(cx, cy, marker="o", lw=2.2, color="#2b7bba", label=f"Temp-scaled (ECE={ece_cal:.3f})")
    axes[0].set_xlabel("Mean predicted probability")
    axes[0].set_ylabel("Empirical malignant fraction")
    axes[0].set_title("(a) Probability calibration reliability", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Panel B: Aleatoric vs. Epistemic Uncertainty on Correct vs. Misclassified Nodules
    correct = oof_df["pred_label"].to_numpy() == y
    ale = oof_df["aleatoric_entropy"].to_numpy(dtype=float)
    epi = oof_df["epistemic_mi"].to_numpy(dtype=float)

    axes[1].scatter(ale[correct], epi[correct], color="#2e8b57", alpha=0.50, s=24, label=f"Correct (n={correct.sum()})")
    axes[1].scatter(ale[~correct], epi[~correct], color="#c44e52", alpha=0.80, s=34, marker="x", label=f"Misclassified (n={(~correct).sum()})")
    axes[1].set_xlabel("Aleatoric uncertainty (expected entropy)")
    axes[1].set_ylabel("Epistemic uncertainty (MC mutual info.)")
    axes[1].set_title("(b) Aleatoric vs. epistemic decomposition", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(alpha=0.25)

    # Panel C: Selective Triage Risk-Coverage Curve (5-fold OOF)
    rc = compute_risk_coverage_curve(
        y_true=y,
        probs=p_cal,
        uncertainty_scores=oof_df["predictive_entropy"].to_numpy(dtype=float),
        threshold=0.50,
        coverages=[1.0, 0.90, 0.80, 0.70, 0.60, 0.50],
    )
    rc_df = pd.DataFrame(rc["curve"])
    axes[2].plot(rc_df["coverage"] * 100, rc_df["retained_accuracy"] * 100, marker="o", lw=2.2, color="#2b7bba")
    axes[2].invert_xaxis()
    axes[2].set_xlabel("Retained coverage (%) [defer uncertain ->]")
    axes[2].set_ylabel("Retained triage accuracy (%)")
    axes[2].set_title(f"(c) Selective triage (err-AUROC={rc['error_detection_auroc']:.3f})", fontweight="bold")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    save_ieee_fig(fig, out_dir, "fig09_calibration_and_uncertainty")


# ------------------------------------------------------------------
# Figure 10: Grad-CAM++ & SHAP Explainability Case Plate
# ------------------------------------------------------------------
def generate_fig10_gradcam_shap(
    model: PulmoGraphX,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tr_rad: torch.Tensor,
    te_patches: torch.Tensor,
    te_rad: torch.Tensor,
    te_coords: torch.Tensor,
    feature_names,
    processed_dir: Path,
    temperature: float,
    device: torch.device,
    target_idx: int,
    out_dir: Path,
) -> None:
    row = test_df.iloc[target_idx]
    nod_id = str(row["nodule_id"])
    patch_np, mask_np = load_patch_and_mask(processed_dir, row["patch_path"])
    ct_slice = patch_np[patch_np.shape[0] // 2] if patch_np.ndim == 3 else patch_np

    p_one = te_patches[target_idx : target_idx + 1]
    r_one = te_rad[target_idx : target_idx + 1]
    c_one = te_coords[target_idx : target_idx + 1]

    gradcam = NoduleGradCAM(model)
    cam = gradcam.generate(
        patches=p_one,
        radiomics=r_one,
        coords=c_one,
        target_idx=0,
        target_class=1,
        method="gradcam++",
        device=device,
    )
    overlay = overlay_heatmap_on_ct(ct_slice, cam, alpha=0.45)

    shap_exp = RadiomicsSHAPExplainer(
        model=model,
        feature_names=feature_names,
        background_radiomics=tr_rad.numpy(),
        device=device,
        temperature=temperature,
    )
    shap_df, _ = shap_exp.explain_local(p_one, r_one, c_one, target_idx=0, nsamples=80)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), gridspec_kw={"width_ratios": [1.0, 1.0, 1.65]})

    axes[0].imshow(ct_slice, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].contour(mask_np, levels=[0.5], colors="lime", linewidths=1.5)
    axes[0].set_title(f"(a) CT center slice + ROI\n({nod_id})", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].contour(mask_np, levels=[0.5], colors="white", linewidths=1.0, linestyles="--")
    axes[1].set_title("(b) Grad-CAM++ saliency overlay", fontweight="bold")
    axes[1].axis("off")

    top_shap = shap_df.head(8).iloc[::-1]
    short_names = [f.replace("original_", "").replace("firstorder_", "FO_").replace("shape2D_", "SH_") for f in top_shap["feature"]]
    colors = ["#c44e52" if v >= 0 else "#2b7bba" for v in top_shap["shap_value"]]
    axes[2].barh(short_names, top_shap["shap_value"], color=colors)
    axes[2].axvline(0.0, color="#111111", lw=0.9)
    axes[2].set_xlabel("SHAP contribution to P(Malignant) [red: higher risk, blue: lower risk]")
    axes[2].set_title("(c) Calibrated local radiomics SHAP drivers", fontweight="bold")
    axes[2].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    save_ieee_fig(fig, out_dir, "fig10_gradcam_and_shap")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 10 300-DPI IEEE conference figures.")
    parser.add_argument("--dataset-config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_gat.yaml")
    parser.add_argument("--out-dir", type=str, default="outputs/ieee_figures")
    args = parser.parse_args()

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    seed_everything(int(model_cfg["experiment"].get("seed", 42)))
    device = get_device(str(model_cfg["experiment"].get("device", "auto")))
    processed_dir = Path(ds_cfg["dataset"]["processed_dir"])
    radiomics_csv = Path(ds_cfg["dataset"]["radiomics_dir"]) / "radiomics_selected.csv"
    metrics_dir = Path(model_cfg["experiment"]["metrics_dir"])
    ckpt_path = Path(model_cfg["experiment"]["checkpoint_dir"]) / "pulmograph_x_hybrid_gat.pt"
    out_dir = Path(args.out_dir)

    print(f"[IEEE Figures] Generating all 10 figures into {out_dir} ...")

    # Figure 1
    generate_fig1_methodology(out_dir)

    # Load 5-fold CV summary & OOF predictions
    cv_summary_path = metrics_dir / "cv5_ablation_and_benchmark_summary.csv"
    cv_oof_path = metrics_dir / "cv5_oof_pulmographx.csv"
    fallback_oof = metrics_dir / "test_predictions_hybrid_gat.csv"

    if cv_oof_path.exists():
        oof_df = pd.read_csv(cv_oof_path)
    elif fallback_oof.exists():
        print("[Warn] cv5_oof_pulmographx.csv not found; falling back to single-split test_predictions_hybrid_gat.csv.")
        oof_df = pd.read_csv(fallback_oof)
    else:
        raise FileNotFoundError("Run `run_cv_benchmark.py` or `run_training.py` before generating IEEE figures.")

    # Figures 2, 5, 6, 9 from OOF predictions
    generate_fig2_disagreement(oof_df, out_dir)
    generate_fig5_ordinal_probabilities(oof_df, out_dir)
    generate_fig6_confusion_matrices(oof_df, out_dir)
    generate_fig9_calibration_and_uncertainty(oof_df, out_dir)

    # Figures 7 & 8 from 5-fold CV summary
    if cv_summary_path.exists():
        cv_df = pd.read_csv(cv_summary_path)
        generate_fig7_model_comparison(cv_df, out_dir)
        generate_fig8_ablation_study(cv_df, out_dir)
    else:
        print("[Warn] Skipping Figs 7 & 8 because cv5_ablation_and_benchmark_summary.csv was not found.")

    # Load trained inductive checkpoint for Figures 3, 4, 10
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run `python scripts/run_training.py` first.")

    train_df, tr_patches, tr_rad, _, feature_names = load_split_tensors(processed_dir, radiomics_csv, "train")
    test_df, te_patches, te_rad, te_coords, _ = load_split_tensors(processed_dir, radiomics_csv, "test")
    train_df = enrich_with_annotator_disagreement(train_df)
    test_df = enrich_with_annotator_disagreement(test_df)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PulmoGraphX(ckpt["model_cfg"], radiomics_dim=int(ckpt["radiomics_dim"]), mode="hybrid_gat").to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    temperature = float(ckpt.get("temperature", 1.0))

    if ckpt.get("reference_bank") is not None:
        model.set_reference_bank(ckpt["reference_bank"])
    else:
        tr_agr = torch.tensor(train_df["agreement_weight"].to_numpy(dtype=np.float32), dtype=torch.float32)
        model.fit_reference_bank(tr_patches, tr_rad, device=device, train_agreement=tr_agr)

    with torch.no_grad():
        det = model(te_patches.to(device), te_rad.to(device), te_coords.to(device), return_details=True)
        probs_te = torch.softmax(det["logits"] / temperature, dim=-1)[:, 1].cpu().numpy()

    # Extract non-self incoming edges across all test queries for Figures 3 & 4
    edge_frames = []
    for idx in range(len(test_df)):
        nb, _ = extract_top_k_gat_neighbors(det, test_df, target_idx=idx, top_k=10, ref_df=train_df)
        if not nb.empty:
            edge_frames.append(nb)
    all_edges_df = pd.concat(edge_frames, ignore_index=True)

    ea_query = all_edges_df[["prior_radiomics_edge", "prior_visual_edge", "source_agreement"]].to_numpy(dtype=float)
    generate_fig3_multirelational_graph(ea_query, out_dir)

    # Pick highest-confidence true-positive test nodule for Ego-Network (Fig 4b) & Grad-CAM++/SHAP (Fig 10)
    tp_indices = np.where((test_df["label"].to_numpy() == 1) & (probs_te >= 0.5))[0]
    target_idx = int(tp_indices[np.argmax(probs_te[tp_indices])]) if len(tp_indices) > 0 else int(np.argmax(probs_te))

    ego_nb, ego_self = extract_top_k_gat_neighbors(det, test_df, target_idx=target_idx, top_k=5, ref_df=train_df)
    generate_fig4_disagreement_attention(
        all_edges_df=all_edges_df,
        ego_target_id=str(test_df.iloc[target_idx]["nodule_id"]),
        ego_prob=float(probs_te[target_idx]),
        ego_nb_df=ego_nb,
        ego_self_attn=ego_self,
        out_dir=out_dir,
    )

    generate_fig10_gradcam_shap(
        model=model,
        train_df=train_df,
        test_df=test_df,
        tr_rad=tr_rad,
        te_patches=te_patches,
        te_rad=te_rad,
        te_coords=te_coords,
        feature_names=feature_names,
        processed_dir=processed_dir,
        temperature=temperature,
        device=device,
        target_idx=target_idx,
        out_dir=out_dir,
    )

    print(f"\n[Done] All 10 IEEE figures generated in {out_dir}.")


if __name__ == "__main__":
    main()