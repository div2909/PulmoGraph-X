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
from src.explainability.graph_attention import (
    build_gat_ego_graph_figure,
    extract_top_k_gat_neighbors,
    format_gat_attention_summary,
)
from src.explainability.shap_explainer import RadiomicsSHAPExplainer
from src.explainability.uncertainty import estimate_mc_dropout_uncertainty
from src.models.pulmograph_x import PulmoGraphX
from src.radiomics.selector import RadiomicsFeatureSelector
from src.training.train import load_split_tensors
from src.utils.perturbations import perturb_mask
from src.utils.seed import get_device

try:
    from src.radiomics.extractor import RadiomicsExtractor

    HAS_PYRADIOMICS = True
except Exception:
    RadiomicsExtractor = None
    HAS_PYRADIOMICS = False

logging.getLogger("radiomics").setLevel(logging.CRITICAL)
try:
    import radiomics as pyrad_pkg

    pyrad_pkg.setVerbosity(60)
except Exception:
    pass

DISCLAIMER_TEXT = (
    "**Research Prototype Disclaimer:** PulmoGraph-X is an academic research and clinical triage prototype **ONLY**. "
    "It is **NOT** a clinically validated or autonomous diagnostic system and must never replace board-certified "
    "radiologist review, biopsy pathology, or clinical management guidelines (e.g., Lung-RADS / Fleischner criteria)."
)

st.set_page_config(
    page_title="PulmoGraph-X | Explainable Pulmonary Nodule Triage",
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


@st.cache_data
def load_oof_lookup(metrics_dir_str: str) -> pd.DataFrame:
    p = Path(metrics_dir_str) / "cv5_oof_pulmographx.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p).set_index("nodule_id", drop=False)


def get_available_modes(model_cfg: dict) -> list[str]:
    ckpt_dir = ROOT / model_cfg["experiment"]["checkpoint_dir"]
    preferred = ["hybrid_gat", "cnn_radiomics", "cnn_gat", "radiomics_only", "cnn_only"]
    available = [m for m in preferred if (ckpt_dir / f"pulmograph_x_{m}.pt").exists()]
    return available or ["hybrid_gat", "radiomics_only", "cnn_only"]


@st.cache_resource(max_entries=1)
def load_artifacts(mode: str):
    ds_cfg, rad_cfg, model_cfg = load_configs()
    device = get_device(str(model_cfg["experiment"].get("device", "auto")))

    processed_dir = ROOT / ds_cfg["dataset"]["processed_dir"]
    radiomics_dir = ROOT / ds_cfg["dataset"]["radiomics_dir"]
    ckpt_path = ROOT / model_cfg["experiment"]["checkpoint_dir"] / f"pulmograph_x_{mode}.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Run `python scripts/run_training.py` first."
        )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PulmoGraphX(
        ckpt["model_cfg"],
        radiomics_dim=int(ckpt["radiomics_dim"]),
        mode=ckpt["mode"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    radiomics_csv = radiomics_dir / "radiomics_selected.csv"
    train_df, tr_patches, tr_rad, _, feature_names = load_split_tensors(
        processed_dir, radiomics_csv, "train"
    )
    test_df, te_patches, te_rad, te_coords, _ = load_split_tensors(
        processed_dir, radiomics_csv, "test"
    )

    if mode in ("hybrid_gat", "cnn_gat"):
        if ckpt.get("reference_bank") is not None:
            model.set_reference_bank(ckpt["reference_bank"])
        else:
            model.fit_reference_bank(tr_patches, tr_rad, device=device)

    temperature = float(ckpt.get("temperature", 1.0))
    best_threshold = float(ckpt.get("best_threshold", 0.50))

    selector = RadiomicsFeatureSelector.load(radiomics_dir / "radiomics_selector.joblib")
    extractor = RadiomicsExtractor(rad_cfg) if HAS_PYRADIOMICS else None

    return {
        "device": device,
        "model": model,
        "train_df": train_df,
        "test_df": test_df,
        "te_patches": te_patches,
        "te_rad": te_rad,
        "te_coords": te_coords,
        "tr_rad": tr_rad,
        "feature_names": feature_names,
        "temperature": temperature,
        "best_threshold": best_threshold,
        "selector": selector,
        "extractor": extractor,
        "processed_dir": processed_dir,
        "ds_cfg": ds_cfg,
        "model_cfg": model_cfg,
    }


def extract_ordinal_probs(
    det_out: dict,
    local_idx: int,
    nod_id: str,
    oof_lookup: pd.DataFrame,
    perturbed: bool,
):
    """Extract live CORAL 5-class probabilities from det_out, falling back to OOF when unperturbed."""
    if isinstance(det_out, dict):
        if "ordinal_probs" in det_out and det_out["ordinal_probs"] is not None:
            probs = det_out["ordinal_probs"][local_idx].detach().cpu().numpy().astype(float)
            if probs.shape == (5,):
                return probs, "Live Checkpoint"
        if "ordinal_logits" in det_out and det_out["ordinal_logits"] is not None:
            cum = torch.sigmoid(det_out["ordinal_logits"][local_idx]).detach().cpu().numpy().astype(float)
            if cum.shape == (4,):
                probs = np.clip(
                    np.array(
                        [1.0 - cum[0], cum[0] - cum[1], cum[1] - cum[2], cum[2] - cum[3], cum[3]],
                        dtype=float,
                    ),
                    0.0,
                    1.0,
                )
                if probs.sum() > 0:
                    probs /= probs.sum()
                return probs, "Live Checkpoint"

    p_cols = [f"ordinal_p{k}" for k in range(1, 6)]
    if (
        not perturbed
        and not oof_lookup.empty
        and nod_id in oof_lookup.index
        and all(c in oof_lookup.columns for c in p_cols)
    ):
        r = oof_lookup.loc[nod_id]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        return np.array([float(r[c]) for c in p_cols], dtype=float), "5-Fold OOF"

    return None, None


def render_ct_gradcam_panel(
    patch: np.ndarray,
    mask: np.ndarray,
    cam: np.ndarray | None,
    slice_offset: int = 0,
):
    mid = patch.shape[0] // 2 if patch.ndim == 3 else 0
    slice_idx = int(np.clip(mid + slice_offset, 0, patch.shape[0] - 1)) if patch.ndim == 3 else 0
    ct_slice = patch[slice_idx] if patch.ndim == 3 else patch
    slice_tag = f"z{slice_offset:+d}" if slice_offset != 0 else "z (center)"

    if cam is not None:
        overlay = overlay_heatmap_on_ct(ct_slice, cam, alpha=0.45)
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))

        axes[0].imshow(ct_slice, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0].contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
        axes[0].set_title(f"CT Patch [{slice_tag}] + Active ROI")
        axes[0].axis("off")

        im = axes[1].imshow(cam, cmap="jet", vmin=0.0, vmax=1.0)
        axes[1].set_title("Grad-CAM++ Saliency")
        axes[1].axis("off")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(overlay)
        axes[2].contour(mask, levels=[0.5], colors="white", linewidths=1.0, linestyles="--")
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(4.0, 4.0))
        ax.imshow(ct_slice, cmap="gray", vmin=0.0, vmax=1.0)
        ax.contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
        ax.set_title(f"CT Patch [{slice_tag}] + ROI (No CNN in radiomics_only)", fontsize=9.5)
        ax.axis("off")

        plt.tight_layout()
        col_img, _ = st.columns([1, 2])
        with col_img:
            st.pyplot(fig)
        plt.close(fig)


def render_shap_bar(shap_df: pd.DataFrame, top_k: int = 8):
    top_df = shap_df.head(top_k).iloc[::-1]
    colors = ["#d9534f" if v >= 0 else "#2b7bba" for v in top_df["shap_value"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(top_df["feature"], top_df["shap_value"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("SHAP Contribution to Calibrated P(Malignant) [Red: Increase Risk | Blue: Decrease Risk]")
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
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.barh(
        y_pos + 0.18,
        plot_df["gat_attention"],
        height=0.35,
        color="#1f77b4",
        label="Learned GAT Attention",
    )
    ax.barh(
        y_pos - 0.18,
        plot_df["prior_radiomics_edge"],
        height=0.35,
        color="#ff7f0e",
        alpha=0.75,
        label="Prior Radiomics Edge",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Weight")
    ax.set_title(f"Learned GAT Attention vs. Prior Edge (Self-Attn={self_attn:.3f})")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main():
    st.title("PulmoGraph-X — Explainable Pulmonary Nodule Triage")
    st.caption(
        "400 Balanced LIDC-IDRI CT Scans | 5-Fold Patient-Grouped CV (N = 735) | "
        "Zero-Leakage TCIA Biopsy Validation (N = 53) | CORAL 1-5 Ordinal Grading"
    )
    st.warning(DISCLAIMER_TEXT)

    _, _, base_model_cfg = load_configs()
    avail_modes = get_available_modes(base_model_cfg)

    with st.sidebar:
        st.header("Inference Controls")
        mode = st.selectbox("Model Ablation Mode", avail_modes, index=0)
        mc_passes = st.slider("MC-Dropout Passes", min_value=5, max_value=50, value=25, step=5)
        ent_thresh = st.slider(
            "Uncertainty Entropy Threshold",
            min_value=0.20,
            max_value=0.95,
            value=0.73,
            step=0.05,
            help="0.73 aligns with ~70% automated coverage (91.6% retained accuracy on held-out test).",
        )

        st.divider()
        st.subheader("Live Boundary-Drift Stress Test")
        if HAS_PYRADIOMICS:
            perturb_mode = st.selectbox("ROI Mask Perturbation", ["none", "erode", "dilate"], index=0)
            perturb_radius = st.slider(
                "Perturbation Radius (px)",
                min_value=0,
                max_value=2,
                value=0 if perturb_mode == "none" else 1,
            )
        else:
            perturb_mode, perturb_radius = "none", 0
            st.caption(
                "Live PyRadiomics mask re-extraction runs in local mode. "
                "Full precomputed boundary-drift results appear in Tab 2."
            )

        st.divider()
        run_shap = st.checkbox("Compute Local SHAP (Radiomics)", value=HAS_PYRADIOMICS)
        shap_nsamples = st.slider("SHAP Kernel Samples", min_value=30, max_value=120, value=60, step=10)

    try:
        art = load_artifacts(mode)
    except Exception as exc:
        st.error(str(exc))
        return

    metrics_dir = ROOT / art["model_cfg"]["experiment"]["metrics_dir"]
    oof_lookup = load_oof_lookup(str(metrics_dir))
    temperature = art["temperature"]
    best_threshold = art["best_threshold"]
    is_inductive = bool(art["model"].has_reference_bank)

    with st.sidebar:
        st.divider()
        st.caption(
            f"**Checkpoint Calibration:** T = `{temperature:.2f}` | "
            f"Decision Cutoff = `{best_threshold:.3f}` | "
            f"Graph Mode = `{'Inductive Train Bank' if is_inductive else 'Direct/Cohort'}`"
        )

    tab_case, tab_cv, tab_figs, tab_bench = st.tabs(
        [
            "1. Case Triage & Explainability",
            "2. 5-Fold CV, Robustness & Biopsy",
            "3. IEEE Manuscript Figures (10)",
            "4. Single-Split Benchmarks",
        ]
    )

    with tab_case:
        test_df = art["test_df"]
        train_df = art["train_df"]
        split_cfg = art["ds_cfg"]["splits"]
        rating_col = split_cfg["rating_col"]

        def format_option(idx: int) -> str:
            r = test_df.iloc[idx]
            rating = float(r[rating_col]) if rating_col in test_df.columns else 0.0
            tag = (
                "Borderline ~3"
                if split_cfg["borderline_low"] <= rating <= split_cfg["borderline_high"]
                else (
                    "Clear Malignant"
                    if rating > split_cfg["borderline_high"]
                    else "Clear Benign"
                )
            )
            sub_tag = (
                " | Subsolid"
                if ("is_subsolid" in test_df.columns and int(r["is_subsolid"]) == 1)
                else ""
            )
            return f"{r['nodule_id']} ({r['patient_id']}) — Rating {rating:.2f} [{tag}{sub_tag}]"

        col_sel, col_slice = st.columns([3, 1])
        with col_sel:
            selected_idx = st.selectbox(
                "Select Test Cohort Nodule",
                options=list(range(len(test_df))),
                format_func=format_option,
            )
        with col_slice:
            slice_offset = st.select_slider(
                "2.5D CT Slice View",
                options=[-1, 0, 1],
                value=0,
                format_func=lambda v: "z-1" if v == -1 else ("z (center)" if v == 0 else "z+1"),
            )

        row = test_df.iloc[selected_idx]
        nod_id = str(row["nodule_id"])
        patch_np, mask_np = load_patch_and_mask(art["processed_dir"], row["patch_path"])

        active_mask = mask_np
        te_rad_active = art["te_rad"].clone()
        is_perturbed = (
            HAS_PYRADIOMICS
            and art["extractor"] is not None
            and perturb_mode != "none"
            and perturb_radius > 0
        )
        if is_perturbed:
            active_mask = perturb_mask(mask_np, mode=perturb_mode, radius=perturb_radius)
            raw_feats = art["extractor"].extract_single(patch_np, active_mask)
            sel_row = art["selector"].transform(pd.DataFrame([raw_feats]))
            te_rad_active[selected_idx] = torch.tensor(
                sel_row[art["feature_names"]].values[0], dtype=torch.float32
            )

        single_mode = is_inductive or (mode not in ("hybrid_gat", "cnn_gat"))
        if single_mode:
            p_in = art["te_patches"][selected_idx : selected_idx + 1]
            r_in = te_rad_active[selected_idx : selected_idx + 1]
            c_in = art["te_coords"][selected_idx : selected_idx + 1]
            active_df = test_df.iloc[[selected_idx]].reset_index(drop=True)
            local_idx = 0
        else:
            p_in = art["te_patches"]
            r_in = te_rad_active
            c_in = art["te_coords"]
            active_df = test_df
            local_idx = selected_idx

        unc = estimate_mc_dropout_uncertainty(
            model=art["model"],
            patches=p_in,
            radiomics=r_in,
            coords=c_in,
            device=art["device"],
            mc_passes=mc_passes,
            entropy_threshold=ent_thresh,
            temperature=temperature,
            decision_threshold=best_threshold,
        )
        with torch.no_grad():
            det_out = art["model"](
                p_in.to(art["device"]),
                r_in.to(art["device"]),
                c_in.to(art["device"]),
                return_details=True,
            )

        prob = float(unc["mean_probs"][local_idx])
        mc_std = float(unc["std_probs"][local_idx])
        entropy = float(unc["predictive_entropy"][local_idx])
        flag = unc["triage_flags"][local_idx]
        rationale = unc["rationales"][local_idx]
        pred_cls = "Malignant" if prob >= best_threshold else "Benign"
        ord_probs, ord_src = extract_ordinal_probs(det_out, local_idx, nod_id, oof_lookup, is_perturbed)
        exp_grade = float(np.dot(ord_probs, np.arange(1, 6))) if ord_probs is not None else None

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Calibrated P(Mal)", f"{prob * 100:.1f}%", delta=f"MC std ±{mc_std:.3f}")
        c2.metric("Model Decision", pred_cls, delta=f"Cutoff {best_threshold:.3f}", delta_color="off")
        c3.metric("Normalized Entropy", f"{entropy:.3f}", delta=f"Thresh {ent_thresh:.2f}", delta_color="off")
        c4.metric(
            "CORAL Grade (1-5)",
            f"{exp_grade:.2f}" if exp_grade is not None else "N/A",
            delta=ord_src or "",
            delta_color="off",
        )
        c5.metric("LIDC Consensus", f"{float(row[rating_col]):.2f} / 5.0")
        c6.metric("Reference Label", "Malignant (1)" if int(row["label"]) == 1 else "Benign (0)")

        if "High Uncertainty" in flag:
            st.error(f"**Triage Status:** {flag} — {rationale}")
        else:
            st.success(f"**Triage Status:** {flag} — {rationale}")

        if ord_probs is not None:
            with st.expander("CORAL 5-Grade Malignancy Probability Distribution", expanded=False):
                ord_df = pd.DataFrame(
                    {
                        "Grade": [
                            "1 (Benign)",
                            "2 (Mod. Benign)",
                            "3 (Indeterminate)",
                            "4 (Mod. Susp.)",
                            "5 (Malignant)",
                        ],
                        "Probability": ord_probs,
                    }
                ).set_index("Grade")
                st.bar_chart(ord_df, height=180)

        st.subheader("1. Visual Saliency (Grad-CAM++)")
        cam = None
        if mode in ("cnn_only", "cnn_radiomics", "cnn_gat", "hybrid_gat"):
            try:
                gradcam = NoduleGradCAM(art["model"])
                cam = gradcam.generate(
                    patches=p_in,
                    radiomics=r_in,
                    coords=c_in,
                    target_idx=local_idx,
                    target_class=1,
                    method="gradcam++",
                    device=art["device"],
                )
            except Exception as exc:
                st.warning(f"Grad-CAM++ unavailable for `{mode}`: {exc}")
        render_ct_gradcam_panel(patch_np, active_mask, cam, slice_offset=slice_offset)

        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("2. Quantitative Radiomics Drivers (Calibrated SHAP)")
            if mode in ("cnn_only", "cnn_gat"):
                st.info(f"Radiomics SHAP is disabled in `{mode}` ablation mode.")
            elif run_shap:
                with st.spinner("Computing local calibrated SHAP attributions..."):
                    shap_exp = RadiomicsSHAPExplainer(
                        model=art["model"],
                        feature_names=art["feature_names"],
                        background_radiomics=art["tr_rad"].numpy(),
                        device=art["device"],
                        temperature=temperature,
                    )
                    shap_df, base_val = shap_exp.explain_local(
                        patches=p_in,
                        cohort_radiomics=r_in,
                        coords=c_in,
                        target_idx=local_idx,
                        nsamples=shap_nsamples,
                    )
                st.caption(
                    f"Expected baseline P(Malignant): `{base_val:.3f}` | "
                    f"Baseline + sum(SHAP): `{base_val + float(shap_df['shap_value'].sum()):.3f}`"
                )
                render_shap_bar(shap_df, top_k=8)
                with st.expander("View All Selected Radiomics SHAP Values"):
                    st.dataframe(shap_df, use_container_width=True)
            else:
                st.info("Enable 'Compute Local SHAP (Radiomics)' in the sidebar to compute attributions.")

        with col_right:
            st.subheader("3. Inductive GATv2 Neighbor Reasoning")
            if mode not in ("hybrid_gat", "cnn_gat"):
                st.info("Graph attention weights are active in `hybrid_gat` and `cnn_gat` modes.")
            else:
                neighbors_df, self_attn = extract_top_k_gat_neighbors(
                    details=det_out,
                    cohort_df=active_df,
                    target_idx=local_idx,
                    top_k=5,
                    cohort_probs=unc["mean_probs"],
                    ref_df=train_df,
                )
                gate_val = (
                    float(det_out["modality_gate"][local_idx].mean().item())
                    if "modality_gate" in det_out
                    else None
                )
                gat_blend = det_out.get("gat_blend_weight", None)
                info_parts = []
                if gate_val is not None:
                    info_parts.append(
                        f"Fusion Gate -> Visual: **{gate_val * 100:.1f}%** | "
                        f"Radiomics: **{(1.0 - gate_val) * 100:.1f}%**"
                    )
                if gat_blend is not None:
                    info_parts.append(f"GAT Residual Blend: **{gat_blend * 100:.1f}%**")
                if info_parts:
                    st.caption(" | ".join(info_parts))

                ego_fig = build_gat_ego_graph_figure(
                    target_nodule_id=nod_id,
                    target_prob=prob,
                    neighbors_df=neighbors_df,
                    self_attn=self_attn,
                )
                st.pyplot(ego_fig)
                plt.close(ego_fig)

                with st.expander("Attention vs. Prior Edge Weights & Clinical Neighbor Table"):
                    render_gat_bar(neighbors_df, self_attn)
                    st.code(
                        format_gat_attention_summary(
                            nod_id, neighbors_df, self_attn, mean_visual_gate=gate_val
                        )
                    )

    with tab_cv:
        st.subheader("Headline 400-Scan Summary (N = 735 Nodules, 5-Fold Patient-Grouped CV)")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("5-Fold ROC-AUC", "0.938 ± 0.021", "OOF 0.934")
        k2.metric("5-Fold F1 (Rank #1)", "0.841 ± 0.036", "Best of 9 models")
        k3.metric("Sensitivity (Rank #1)", "0.840 ± 0.051", "+2.5% vs Fusion")
        k4.metric("CORAL Within-±1 Acc", "96.7%", "MAE 0.444 | rho 0.822")
        k5.metric("TCIA Biopsy OOF (N=53)", "0.724 AUC", "F1 0.805 | Prec 0.861")

        st.subheader("5-Fold Patient-Grouped Cross-Validation (Controlled Ablations & Baselines)")
        cv_csv = metrics_dir / "cv5_ablation_and_benchmark_summary.csv"
        if cv_csv.exists():
            st.dataframe(pd.read_csv(cv_csv), use_container_width=True, hide_index=True)
        else:
            st.warning("Run `python scripts/run_cv_benchmark.py` to generate 5-fold CV results.")

        st.divider()
        st.subheader("Zero-Leakage External TCIA Biopsy Validation (5-Fold OOF, N = 53 Patients)")
        biopsy_oof_csv = metrics_dir / "biopsy_oof_n53.csv"
        if biopsy_oof_csv.exists():
            st.dataframe(pd.read_csv(biopsy_oof_csv), use_container_width=True, hide_index=True)
            st.caption(
                "Zero-leakage patient-level max-risk evaluation across all 53 biopsy-confirmed TCIA patients "
                "(12 benign, 41 malignant; 95% CI [0.563, 0.872]) without retraining on pathology labels."
            )
        biopsy_split_csv = metrics_dir / "biopsy_pathology_validation.csv"
        if biopsy_split_csv.exists():
            with st.expander("Single Held-Out Split Biopsy Breakdown (N = 8 / 11)"):
                st.dataframe(pd.read_csv(biopsy_split_csv), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Robustness & Selective Triage (Error-Detection AUROC = 0.800)")
        rob_png = metrics_dir / "robustness_and_triage_curves.png"
        if rob_png.exists():
            st.image(
                str(rob_png),
                caption="Segmentation Mask Boundary-Drift (vs. RF/XGBoost) & Selective Triage Risk-Coverage",
                use_container_width=True,
            )

        col_r1, col_r2 = st.columns([3, 2])
        with col_r1:
            rob_csv = metrics_dir / "robustness_suite_summary.csv"
            if rob_csv.exists():
                st.caption("Mask Drift, CT Noise, Radiomics Perturbation & Graph Topology Sweep")
                st.dataframe(pd.read_csv(rob_csv), use_container_width=True, hide_index=True)
        with col_r2:
            rc_csv = metrics_dir / "risk_coverage_curve.csv"
            if rc_csv.exists():
                st.caption("Selective Triage Risk-Coverage Table")
                st.dataframe(pd.read_csv(rc_csv), use_container_width=True, hide_index=True)

    with tab_figs:
        figs_dir = ROOT / "outputs" / "ieee_figures"
        st.subheader("All 10 Publication-Ready IEEE Manuscript Figures (300 DPI + Vector PDF)")
        fig_files = sorted(figs_dir.glob("*.png"))
        if not fig_files:
            st.warning("No figures found in `outputs/ieee_figures/`. Run `python scripts/generate_ieee_figures.py`.")
        else:
            pick_fig = st.selectbox("Inspect Full-Resolution Figure", [f.name for f in fig_files])
            st.image(str(figs_dir / pick_fig), caption=pick_fig, use_container_width=True)

            with st.expander("View All 10 Figures Grid"):
                cols = st.columns(2)
                for i, fp in enumerate(fig_files):
                    cols[i % 2].image(str(fp), caption=fp.name, use_container_width=True)

    with tab_bench:
        st.info(DISCLAIMER_TEXT)
        st.subheader("Single-Split Comparative Benchmark (Held-Out Test Split)")
        t1_csv = metrics_dir / "table1_comparative_performance.csv"
        if t1_csv.exists():
            st.dataframe(pd.read_csv(t1_csv), use_container_width=True, hide_index=True)
        else:
            st.warning("Run `python scripts/run_comparative_benchmark.py` to generate single-split Table 1.")

        ci_csv = metrics_dir / "table1_bootstrap_cis.csv"
        if ci_csv.exists():
            with st.expander("Single-Split 95% Stratified Bootstrap Confidence Intervals"):
                st.dataframe(pd.read_csv(ci_csv), use_container_width=True, hide_index=True)

        t1_png = metrics_dir / "table1_comparative_roc_pr.png"
        if t1_png.exists():
            st.image(
                str(t1_png),
                caption="Single-Split Comparative ROC & Precision-Recall Curves",
                use_container_width=True,
            )

        st.divider()
        st.subheader("Single-Split Ablation & Cohort Breakdown")
        ablation_csv = metrics_dir / "ablation_results.csv"
        if ablation_csv.exists():
            st.dataframe(pd.read_csv(ablation_csv), use_container_width=True, hide_index=True)

        borderline_csv = metrics_dir / "stress_test_borderline.csv"
        if borderline_csv.exists():
            st.subheader("Clear vs. Borderline (~3) vs. Subsolid Mimics")
            st.dataframe(pd.read_csv(borderline_csv), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()