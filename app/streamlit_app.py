import logging
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ct_loader import load_patch_and_mask
from src.explainability.gradcam import NoduleGradCAM, overlay_heatmap_on_ct
from src.explainability.graph_attention import extract_top_k_gat_neighbors, format_gat_attention_summary
from src.explainability.shap_explainer import RadiomicsSHAPExplainer
from src.explainability.uncertainty import estimate_mc_dropout_uncertainty
from src.models.pulmograph_x import PulmoGraphX
from src.radiomics.extractor import RadiomicsExtractor
from src.radiomics.selector import RadiomicsFeatureSelector
from src.training.train import load_split_tensors
from src.utils.perturbations import perturb_mask
from src.utils.seed import get_device

# Silence PyRadiomics chatter inside Streamlit
logging.getLogger("radiomics").setLevel(logging.CRITICAL)
try:
    import radiomics as pyrad_pkg
    pyrad_pkg.setVerbosity(60)
except Exception:
    pass

DISCLAIMER_TEXT = (
    "**Clinical Decision-Support Disclaimer:** PulmoGraph-X is a research and clinical triage aid **ONLY**. "
    "It is **NOT** an autonomous medical diagnosis system and must never replace board-certified radiologist "
    "interpretation, biopsy pathology, or clinical guidelines (e.g., Lung-RADS / Fleischner criteria)."
)


st.set_page_config(
    page_title="PulmoGraph-X | Pulmonary Nodule Triage Prototype",
    layout="wide",
)


@st.cache_resource
def load_configs():
    with open(ROOT / "configs/dataset_lidc.yaml", "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(ROOT / "configs/radiomics.yaml", "r", encoding="utf-8") as f:
        rad_cfg = yaml.safe_load(f)
    with open(ROOT / "configs/model_gat.yaml", "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    return ds_cfg, rad_cfg, model_cfg


@st.cache_resource
def load_artifacts(mode: str):
    ds_cfg, rad_cfg, model_cfg = load_configs()
    device = get_device(str(model_cfg["experiment"].get("device", "auto")))

    processed_dir = ROOT / ds_cfg["dataset"]["processed_dir"]
    radiomics_dir = ROOT / ds_cfg["dataset"]["radiomics_dir"]
    ckpt_path = ROOT / model_cfg["experiment"]["checkpoint_dir"] / f"pulmograph_x_{mode}.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run `python scripts/run_training.py` first.")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PulmoGraphX(ckpt["model_cfg"], radiomics_dim=int(ckpt["radiomics_dim"]), mode=ckpt["mode"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    radiomics_csv = radiomics_dir / "radiomics_selected.csv"
    _, _, tr_rad, _, feature_names = load_split_tensors(processed_dir, radiomics_csv, "train")
    test_df, te_patches, te_rad, te_coords, _ = load_split_tensors(processed_dir, radiomics_csv, "test")

    selector = RadiomicsFeatureSelector.load(radiomics_dir / "radiomics_selector.joblib")
    extractor = RadiomicsExtractor(rad_cfg)

    return {
        "device": device,
        "model": model,
        "test_df": test_df,
        "te_patches": te_patches,
        "te_rad": te_rad,
        "te_coords": te_coords,
        "tr_rad": tr_rad,
        "feature_names": feature_names,
        "selector": selector,
        "extractor": extractor,
        "processed_dir": processed_dir,
        "ds_cfg": ds_cfg,
        "model_cfg": model_cfg,
    }


def render_ct_gradcam_panel(patch: np.ndarray, mask: np.ndarray, cam: np.ndarray | None):
    ct_slice = patch[patch.shape[0] // 2] if patch.ndim == 3 else patch
    if cam is not None:
        overlay = overlay_heatmap_on_ct(ct_slice, cam, alpha=0.45)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
        axes[0].imshow(ct_slice, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0].contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
        axes[0].set_title("CT Patch + Active ROI")
        axes[0].axis("off")

        im = axes[1].imshow(cam, cmap="jet", vmin=0.0, vmax=1.0)
        axes[1].set_title("Grad-CAM++ Saliency")
        axes[1].axis("off")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(overlay)
        axes[2].contour(mask, levels=[0.5], colors="white", linewidths=1.0, linestyles="--")
        axes[2].set_title("Overlay")
        axes[2].axis("off")
    else:
        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        ax.imshow(ct_slice, cmap="gray", vmin=0.0, vmax=1.0)
        ax.contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
        ax.set_title("CT Patch + Active ROI (No CNN in radiomics_only)")
        ax.axis("off")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_shap_bar(shap_df: pd.DataFrame, top_k: int = 8):
    top_df = shap_df.head(top_k).iloc[::-1]
    colors = ["#d9534f" if v >= 0 else "#2b7bba" for v in top_df["shap_value"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(top_df["feature"], top_df["shap_value"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("SHAP Contribution to P(Malignant)  [Red: ↑ Risk | Blue: ↓ Risk]")
    ax.set_title("Top Selected Radiomics Drivers (Local SHAP)")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_gat_bar(neighbors_df: pd.DataFrame, self_attn: float):
    if neighbors_df.empty:
        st.info("No external graph neighbors connected.")
        return
    plot_df = neighbors_df.iloc[::-1]
    y_pos = np.arange(len(plot_df))
    labels = [
        f"{r['nodule_id']} ({'Mal' if r['true_label'] == 1 else 'Ben'})"
        for _, r in plot_df.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(y_pos + 0.18, plot_df["gat_attention"], height=0.35, color="#1f77b4", label="Learned GAT Attention")
    ax.barh(y_pos - 0.18, plot_df["prior_radiomics_edge"], height=0.35, color="#ff7f0e", alpha=0.75, label="Prior Radiomics Edge")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Weight")
    ax.set_title(f"Top-k Cohort Neighbor Attention (Self-Attn={self_attn:.3f})")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main():
    st.title("PulmoGraph-X — Explainable Pulmonary Nodule Triage")
    st.warning(DISCLAIMER_TEXT)

    with st.sidebar:
        st.header("Inference Controls")
        mode = st.selectbox("Model Ablation Mode", ["hybrid_gat", "radiomics_only", "cnn_only"], index=0)
        mc_passes = st.slider("MC-Dropout Passes", min_value=5, max_value=50, value=25, step=5)
        ent_thresh = st.slider("Uncertainty Entropy Threshold", min_value=0.15, max_value=0.85, value=0.45, step=0.05)

        st.divider()
        st.subheader("Live Boundary-Drift Stress Test")
        perturb_mode = st.selectbox("ROI Mask Perturbation", ["none", "erode", "dilate"], index=0)
        perturb_radius = st.slider("Perturbation Radius (px)", min_value=0, max_value=2, value=0 if perturb_mode == "none" else 1)

        st.divider()
        run_shap = st.checkbox("Compute Local SHAP (Radiomics)", value=True)
        shap_nsamples = st.slider("SHAP Kernel Samples", min_value=30, max_value=120, value=60, step=10)

    try:
        art = load_artifacts(mode)
    except Exception as exc:
        st.error(str(exc))
        return

    tab_case, tab_bench = st.tabs(["Case Triage & Explainability", "Ablation & Stress-Test Benchmarks"])

    with tab_case:
        test_df = art["test_df"]
        split_cfg = art["ds_cfg"]["splits"]
        rating_col = split_cfg["rating_col"]

        def format_option(idx: int) -> str:
            r = test_df.iloc[idx]
            rating = float(r[rating_col]) if rating_col in test_df.columns else 0.0
            tag = (
                "Borderline ~3"
                if split_cfg["borderline_low"] <= rating <= split_cfg["borderline_high"]
                else ("Clear Malignant" if rating > split_cfg["borderline_high"] else "Clear Benign")
            )
            sub_tag = " | Subsolid" if ("is_subsolid" in test_df.columns and int(r["is_subsolid"]) == 1) else ""
            return f"{r['nodule_id']} ({r['patient_id']}) — Rating {rating:.2f} [{tag}{sub_tag}]"

        selected_idx = st.selectbox(
            "Select Test Cohort Nodule",
            options=list(range(len(test_df))),
            format_func=format_option,
        )

        row = test_df.iloc[selected_idx]
        nod_id = str(row["nodule_id"])
        patch_np, mask_np = load_patch_and_mask(art["processed_dir"], row["patch_path"])

        # Apply optional live mask perturbation and re-extract radiomics for the selected nodule
        active_mask = mask_np
        te_rad = art["te_rad"].clone()
        if perturb_mode != "none" and perturb_radius > 0:
            active_mask = perturb_mask(mask_np, mode=perturb_mode, radius=perturb_radius)
            raw_feats = art["extractor"].extract_single(patch_np, active_mask)
            sel_row = art["selector"].transform(pd.DataFrame([raw_feats]))
            te_rad[selected_idx] = torch.tensor(sel_row[art["feature_names"]].values[0], dtype=torch.float32)

        # MC-Dropout uncertainty + deterministic details
        unc = estimate_mc_dropout_uncertainty(
            model=art["model"],
            patches=art["te_patches"],
            radiomics=te_rad,
            coords=art["te_coords"],
            device=art["device"],
            mc_passes=mc_passes,
            entropy_threshold=ent_thresh,
        )
        with torch.no_grad():
            det_out = art["model"](
                art["te_patches"].to(art["device"]),
                te_rad.to(art["device"]),
                art["te_coords"].to(art["device"]),
                return_details=True,
            )

        prob = float(unc["mean_probs"][selected_idx])
        mc_std = float(unc["std_probs"][selected_idx])
        entropy = float(unc["predictive_entropy"][selected_idx])
        flag = unc["triage_flags"][selected_idx]
        rationale = unc["rationales"][selected_idx]

        # Top KPI strip
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Malignancy Probability", f"{prob * 100:.1f}%", delta=f"MC std ±{mc_std:.3f}")
        c2.metric("Normalized Entropy", f"{entropy:.3f}", delta=f"Thresh {ent_thresh:.2f}", delta_color="off")
        c3.metric("LIDC Consensus Rating", f"{float(row[rating_col]):.2f} / 5.0")
        c4.metric("Reference Label (Eval)", "Malignant (1)" if int(row["label"]) == 1 else "Benign (0)")

        if "High Uncertainty" in flag:
            st.error(f"**Triage Status:** {flag} — {rationale}")
        else:
            st.success(f"**Triage Status:** {flag} — {rationale}")

        st.subheader("1. Visual Saliency (Grad-CAM++)")
        cam = None
        if mode in ("cnn_only", "hybrid_gat"):
            gradcam = NoduleGradCAM(art["model"])
            cam = gradcam.generate(
                patches=art["te_patches"],
                radiomics=te_rad,
                coords=art["te_coords"],
                target_idx=selected_idx,
                target_class=1,
                method="gradcam++",
                device=art["device"],
            )
        render_ct_gradcam_panel(patch_np, active_mask, cam)

        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("2. Quantitative Radiomics Drivers (SHAP)")
            if mode == "cnn_only":
                st.info("Radiomics SHAP is disabled in `cnn_only` ablation mode.")
            elif run_shap:
                with st.spinner("Computing local SHAP attributions..."):
                    shap_exp = RadiomicsSHAPExplainer(
                        model=art["model"],
                        feature_names=art["feature_names"],
                        background_radiomics=art["tr_rad"].numpy(),
                        device=art["device"],
                    )
                    shap_df, base_val = shap_exp.explain_local(
                        patches=art["te_patches"],
                        cohort_radiomics=te_rad,
                        coords=art["te_coords"],
                        target_idx=selected_idx,
                        nsamples=shap_nsamples,
                    )
                st.caption(f"Expected cohort baseline P(Malignant): {base_val:.3f}")
                render_shap_bar(shap_df, top_k=8)
                with st.expander("View All Selected Radiomics SHAP Values"):
                    st.dataframe(shap_df, use_container_width=True)
            else:
                st.info("Enable 'Compute Local SHAP' in the sidebar to inspect radiomics attributions.")

        with col_right:
            st.subheader("3. Radiomics-Guided GAT Neighbor Reasoning")
            if mode != "hybrid_gat":
                st.info("Graph attention weights are only active in `hybrid_gat` mode.")
            else:
                neighbors_df, self_attn = extract_top_k_gat_neighbors(
                    details=det_out,
                    cohort_df=test_df,
                    target_idx=selected_idx,
                    top_k=5,
                    cohort_probs=unc["mean_probs"],
                )
                gate_val = float(det_out["modality_gate"][selected_idx].mean().item())
                st.caption(
                    f"Gated Fusion Balance -> Visual: **{gate_val * 100:.1f}%** | "
                    f"Radiomics: **{(1.0 - gate_val) * 100:.1f}%**"
                )
                render_gat_bar(neighbors_df, self_attn)
                with st.expander("Clinical Neighbor Summary"):
                    st.code(format_gat_attention_summary(nod_id, neighbors_df, self_attn, mean_visual_gate=gate_val))

    with tab_bench:
        st.info(DISCLAIMER_TEXT)
        metrics_dir = ROOT / art["model_cfg"]["experiment"]["metrics_dir"]

        st.subheader("Model Ablation Comparison (Test Set)")
        ablation_csv = metrics_dir / "ablation_results.csv"
        if ablation_csv.exists():
            st.dataframe(pd.read_csv(ablation_csv), use_container_width=True)
        else:
            st.warning("Run `python scripts/run_training.py` to generate ablation results.")

        roc_png = metrics_dir / "ablation_roc_calibration.png"
        if roc_png.exists():
            st.image(str(roc_png), caption="ROC & Calibration Reliability Curves", use_container_width=True)

        st.divider()
        st.subheader("Segmentation Boundary-Drift Stress Test")
        stress_png = metrics_dir / "stress_test_boundary.png"
        if stress_png.exists():
            st.image(str(stress_png), caption="Mask Erosion / Dilation Robustness", use_container_width=True)

        boundary_csv = metrics_dir / "stress_test_boundary.csv"
        if boundary_csv.exists():
            st.dataframe(pd.read_csv(boundary_csv), use_container_width=True)

        st.subheader("Clear vs. Borderline (~3) vs. Subsolid Mimics")
        borderline_csv = metrics_dir / "stress_test_borderline.csv"
        if borderline_csv.exists():
            st.dataframe(pd.read_csv(borderline_csv), use_container_width=True)


if __name__ == "__main__":
    main()