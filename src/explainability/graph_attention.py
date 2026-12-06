from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def extract_top_k_gat_neighbors(
    details: Dict[str, Any],
    cohort_df: pd.DataFrame,
    target_idx: int,
    top_k: int = 5,
    include_self: bool = False,
    cohort_probs: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, float]:
    """
    Extract incoming GAT attention weights for `target_idx` from model(return_details=True).
    Returns (top_k_neighbors_df, self_attention_weight).
    """
    if "attention" not in details or details["attention"] is None:
        raise ValueError("GAT attention weights not found in forward details (ensure mode='hybrid_gat').")

    edge_index, alpha = details["attention"]
    edge_index_np = edge_index.detach().cpu().numpy()
    # Average attention weights across GAT heads -> shape (E,)
    alpha_mean = alpha.detach().cpu().mean(dim=-1).numpy()

    graph = details.get("graph")
    prior_weights = (
        graph.edge_attr.detach().cpu().squeeze(-1).numpy()
        if (graph is not None and graph.edge_attr is not None)
        else np.ones_like(alpha_mean)
    )

    incoming_mask = edge_index_np[1] == target_idx
    src_nodes = edge_index_np[0][incoming_mask]
    attn_vals = alpha_mean[incoming_mask]
    prior_vals = prior_weights[incoming_mask]

    self_attn = 0.0
    rows = []
    for src, attn, prior in zip(src_nodes, attn_vals, prior_vals):
        src_i = int(src)
        if src_i == target_idx:
            self_attn = float(attn)
            if not include_self:
                continue

        rec = cohort_df.iloc[src_i]
        row = {
            "neighbor_idx": src_i,
            "nodule_id": str(rec["nodule_id"]),
            "patient_id": str(rec["patient_id"]),
            "gat_attention": float(attn),
            "prior_radiomics_edge": float(prior),
            "true_label": int(rec["label"]) if "label" in cohort_df.columns else -1,
        }
        if "malignancy_rating" in cohort_df.columns:
            row["malignancy_rating"] = float(rec["malignancy_rating"])
        if cohort_probs is not None:
            row["pred_prob_malignant"] = float(cohort_probs[src_i])
        rows.append(row)

    neighbors_df = pd.DataFrame(rows)
    if not neighbors_df.empty:
        neighbors_df = neighbors_df.sort_values("gat_attention", ascending=False).head(top_k).reset_index(drop=True)

    return neighbors_df, self_attn


def format_gat_attention_summary(
    target_nodule_id: str,
    neighbors_df: pd.DataFrame,
    self_attn: float,
    mean_visual_gate: Optional[float] = None,
) -> str:
    """Create a concise, clinician-readable text summary of GAT neighborhood reasoning."""
    lines = [f"Target Nodule: {target_nodule_id} | Self-Attention Weight: {self_attn:.3f}"]
    if mean_visual_gate is not None:
        lines.append(
            f"Fusion Gate Balance: Visual={mean_visual_gate * 100:.1f}% | Radiomics={(1.0 - mean_visual_gate) * 100:.1f}%"
        )

    if neighbors_df.empty:
        lines.append("No external graph neighbors connected.")
        return "\n".join(lines)

    lines.append("Top Attended Cohort Neighbors:")
    for _, r in neighbors_df.iterrows():
        rating_str = f", rating={r['malignancy_rating']:.2f}" if "malignancy_rating" in r else ""
        prob_str = f", P(mal)={r['pred_prob_malignant']:.2f}" if "pred_prob_malignant" in r else ""
        label_str = "Malignant" if r["true_label"] == 1 else ("Benign" if r["true_label"] == 0 else "Unknown")
        lines.append(
            f"  - {r['nodule_id']} ({label_str}{rating_str}{prob_str}): "
            f"GAT attn={r['gat_attention']:.3f} (prior edge={r['prior_radiomics_edge']:.3f})"
        )
    return "\n".join(lines)


def save_gat_attention_plot(
    neighbors_df: pd.DataFrame,
    self_attn: float,
    output_path: Path,
    title: str = "GAT Multi-Head Neighbor Attention",
) -> None:
    """Save horizontal comparison plot of learned GAT attention vs. prior radiomics edge weight."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if neighbors_df.empty:
        return

    plot_df = neighbors_df.iloc[::-1]
    y_pos = np.arange(len(plot_df))
    labels = [
        f"{r['nodule_id']} ({'Mal' if r['true_label'] == 1 else 'Ben'})"
        for _, r in plot_df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(y_pos + 0.18, plot_df["gat_attention"], height=0.35, color="#1f77b4", label="Learned GAT Attention")
    ax.barh(y_pos - 0.18, plot_df["prior_radiomics_edge"], height=0.35, color="#ff7f0e", alpha=0.75, label="Prior Radiomics-Guided Edge")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Weight")
    ax.set_title(f"{title} (Self-Attn={self_attn:.3f})", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)