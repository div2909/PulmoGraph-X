from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def extract_top_k_gat_neighbors(
    details: Dict[str, Any],
    cohort_df: pd.DataFrame,
    target_idx: int,
    top_k: int = 5,
    include_self: bool = False,
    cohort_probs: Optional[np.ndarray] = None,
    ref_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, float]:
    """
    Extract incoming GAT attention weights for `target_idx` from model(return_details=True).
    Supports both transductive cohort graphs and inductive training-reference-bank graphs
    (where nodes 0..Q-1 come from `cohort_df` and Q..Q+R-1 come from `ref_df`),
    and reads 1-channel or 3-channel multi-relational edge attributes.
    """
    if "attention" not in details or details["attention"] is None:
        raise ValueError("GAT attention weights not found in forward details (ensure graph mode).")

    edge_index, alpha = details["attention"]
    edge_index_np = edge_index.detach().cpu().numpy()
    alpha_mean = alpha.detach().cpu().mean(dim=-1).numpy()

    graph = details.get("graph")
    if graph is not None and graph.edge_attr is not None:
        ea_np = graph.edge_attr.detach().cpu().numpy()
        if ea_np.ndim == 2 and ea_np.shape[1] >= 3:
            prior_rad_all = ea_np[:, 0]
            prior_vis_all = ea_np[:, 1]
            prior_agr_all = ea_np[:, 2]
        else:
            prior_rad_all = ea_np.reshape(-1)
            prior_vis_all = prior_rad_all
            prior_agr_all = np.ones_like(prior_rad_all)
    else:
        prior_rad_all = np.ones_like(alpha_mean)
        prior_vis_all = np.ones_like(alpha_mean)
        prior_agr_all = np.ones_like(alpha_mean)

    using_ref_bank = bool(details.get("using_reference_bank", False))
    n_query = int(details.get("num_query_nodes", len(cohort_df)))

    incoming_mask = edge_index_np[1] == target_idx
    src_nodes = edge_index_np[0][incoming_mask]
    attn_vals = alpha_mean[incoming_mask]
    prad_vals = prior_rad_all[incoming_mask]
    pvis_vals = prior_vis_all[incoming_mask]
    pagr_vals = prior_agr_all[incoming_mask]

    self_attn = 0.0
    rows = []
    for src, attn, prad, pvis, pagr in zip(src_nodes, attn_vals, prad_vals, pvis_vals, pagr_vals):
        src_i = int(src)
        if src_i == target_idx:
            self_attn = float(attn)
            if not include_self:
                continue

        if using_ref_bank and src_i >= n_query:
            ref_idx = src_i - n_query
            if ref_df is None or ref_idx >= len(ref_df):
                continue
            rec = ref_df.iloc[ref_idx]
            source_pool = "Train Reference Bank"
            prob_val = None
        else:
            if src_i >= len(cohort_df):
                continue
            rec = cohort_df.iloc[src_i]
            source_pool = "Test Cohort"
            prob_val = (
                float(cohort_probs[src_i])
                if (cohort_probs is not None and src_i < len(cohort_probs))
                else None
            )

        row = {
            "neighbor_idx": src_i,
            "nodule_id": str(rec["nodule_id"]),
            "patient_id": str(rec["patient_id"]),
            "source_pool": source_pool,
            "gat_attention": float(attn),
            "prior_radiomics_edge": float(prad),
            "prior_visual_edge": float(pvis),
            "source_agreement": float(pagr),
            "true_label": int(rec["label"]) if "label" in rec.index else -1,
        }
        if "malignancy_rating" in rec.index and pd.notna(rec["malignancy_rating"]):
            row["malignancy_rating"] = float(rec["malignancy_rating"])
        if prob_val is not None:
            row["pred_prob_malignant"] = prob_val
        rows.append(row)

    neighbors_df = pd.DataFrame(rows)
    if not neighbors_df.empty:
        neighbors_df = (
            neighbors_df.sort_values("gat_attention", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )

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
            f"Fusion Gate Balance: Visual={mean_visual_gate * 100:.1f}% | "
            f"Radiomics={(1.0 - mean_visual_gate) * 100:.1f}%"
        )

    if neighbors_df.empty:
        lines.append("No external graph neighbors connected.")
        return "\n".join(lines)

    pool_label = (
        neighbors_df["source_pool"].iloc[0] if "source_pool" in neighbors_df.columns else "Cohort"
    )
    lines.append(f"Top Attended Neighbors ({pool_label}):")
    for _, r in neighbors_df.iterrows():
        rating_str = (
            f", rating={r['malignancy_rating']:.2f}"
            if "malignancy_rating" in r and pd.notna(r["malignancy_rating"])
            else ""
        )
        prob_str = (
            f", P(mal)={r['pred_prob_malignant']:.2f}"
            if "pred_prob_malignant" in r and pd.notna(r["pred_prob_malignant"])
            else ""
        )
        agr_str = (
            f", agree={r['source_agreement']:.2f}"
            if "source_agreement" in r and pd.notna(r["source_agreement"])
            else ""
        )
        label_str = (
            "Malignant"
            if r["true_label"] == 1
            else ("Benign" if r["true_label"] == 0 else "Unknown")
        )
        lines.append(
            f"  - {r['nodule_id']} ({label_str}{rating_str}{prob_str}{agr_str}): "
            f"GAT attn={r['gat_attention']:.3f} (prior rad={r['prior_radiomics_edge']:.3f})"
        )
    return "\n".join(lines)


def build_gat_ego_graph_figure(
    target_nodule_id: str,
    target_prob: float,
    neighbors_df: pd.DataFrame,
    self_attn: float,
    title: str = "Inductive GATv2 Ego-Network",
) -> plt.Figure:
    """Build a radial ego-network matplotlib Figure showing target nodule and attended neighbors."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.set_aspect("equal")
    ax.axis("off")

    n = len(neighbors_df)
    if n > 0:
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) + np.pi / 6.0
        max_attn = max(float(neighbors_df["gat_attention"].max()), 1e-4)

        for angle, (_, row) in zip(angles, neighbors_df.iterrows()):
            x, y = 1.0 * np.cos(angle), 1.0 * np.sin(angle)
            attn = float(row["gat_attention"])
            prior = float(row["prior_radiomics_edge"])
            lw = 1.2 + 5.0 * (attn / max_attn)

            ax.plot([0.0, x], [0.0, y], color="#4a6fa5", linewidth=lw, alpha=0.75, zorder=1)
            mx, my = 0.52 * x, 0.52 * y
            ax.text(
                mx,
                my,
                f"α={attn:.2f}\n(p={prior:.2f})",
                fontsize=7.5,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.9),
                zorder=3,
            )

            color = (
                "#d9534f"
                if row["true_label"] == 1
                else ("#2b7bba" if row["true_label"] == 0 else "#777777")
            )
            ax.scatter([x], [y], s=750, color=color, edgecolors="black", linewidths=1.2, zorder=4)
            lbl = "Mal" if row["true_label"] == 1 else ("Ben" if row["true_label"] == 0 else "Unk")
            rating = (
                f"\nR={row['malignancy_rating']:.1f}"
                if "malignancy_rating" in row and pd.notna(row["malignancy_rating"])
                else ""
            )
            ax.text(
                x * 1.28,
                y * 1.28,
                f"{row['nodule_id']}\n({lbl}){rating}",
                fontsize=8,
                ha="center",
                va="center",
                fontweight="bold",
            )

    center_color = "#f0ad4e"
    ax.scatter([0.0], [0.0], s=1150, color=center_color, edgecolors="black", linewidths=2.0, zorder=5)
    ax.text(
        0.0,
        0.0,
        f"TARGET\n{target_nodule_id}\nP={target_prob:.2f}\nself={self_attn:.2f}",
        fontsize=7.5,
        ha="center",
        va="center",
        fontweight="bold",
        zorder=6,
    )

    ax.set_xlim(-1.62, 1.62)
    ax.set_ylim(-1.58, 1.58)
    ax.set_title(
        f"{title}\n(Red=Malignant Ref | Blue=Benign Ref | Edge Width ∝ GAT Attention)",
        fontsize=9.5,
        fontweight="bold",
    )
    plt.tight_layout()
    return fig


def save_gat_ego_graph_plot(
    target_nodule_id: str,
    target_prob: float,
    neighbors_df: pd.DataFrame,
    self_attn: float,
    output_path: Path,
    title: str = "Inductive GATv2 Ego-Network",
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = build_gat_ego_graph_figure(target_nodule_id, target_prob, neighbors_df, self_attn, title=title)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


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
    ax.barh(
        y_pos - 0.18,
        plot_df["prior_radiomics_edge"],
        height=0.35,
        color="#ff7f0e",
        alpha=0.75,
        label="Prior Radiomics-Guided Edge",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Weight")
    ax.set_title(f"{title} (Self-Attn={self_attn:.3f})", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)