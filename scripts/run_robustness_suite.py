import argparse
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.ndimage import binary_dilation, binary_erosion
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ct_loader import load_patch_and_mask
from src.explainability.graph_attention import (
    extract_top_k_gat_neighbors,
    save_gat_ego_graph_plot,
)
from src.explainability.uncertainty import (
    compute_risk_coverage_curve,
    estimate_mc_dropout_uncertainty,
)
from src.models.pulmograph_x import PulmoGraphX
from src.radiomics.extractor import RadiomicsExtractor
from src.radiomics.selector import RadiomicsFeatureSelector
from src.training.train import load_split_tensors
from src.utils.calibration import predict_logits_4view_tta
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import get_device, seed_everything


def perturb_mask(mask: np.ndarray, op: str, radius: int) -> np.ndarray:
    if op == "clean" or radius <= 0:
        return (mask > 0).astype(np.uint8)
    m = mask > 0
    out = binary_erosion(m, iterations=radius) if op == "erode" else binary_dilation(m, iterations=radius)
    # Guard against erasing tiny nodules completely
    if int(out.sum()) < 4:
        return m.astype(np.uint8)
    return out.astype(np.uint8)


def load_or_fit_selector(
    radiomics_dir: Path,
    train_df: pd.DataFrame,
    rad_cfg: Dict,
) -> RadiomicsFeatureSelector:
    joblib_path = radiomics_dir / "radiomics_selector.joblib"
    if joblib_path.exists():
        return RadiomicsFeatureSelector.load(joblib_path)

    raw_csv = radiomics_dir / "radiomics_raw.csv"
    if not raw_csv.exists():
        raise FileNotFoundError(f"Neither {joblib_path} nor {raw_csv} exists.")
    raw_df = pd.read_csv(raw_csv)
    raw_df["nodule_id"] = raw_df["nodule_id"].astype(str)

    tr_sub = train_df[["nodule_id", "label"]].copy()
    tr_sub["nodule_id"] = tr_sub["nodule_id"].astype(str)
    sub = tr_sub.merge(raw_df, on="nodule_id", how="inner")

    feat_cols = [c for c in raw_df.columns if c not in ("nodule_id", "patient_id", "split", "label")]
    sel = RadiomicsFeatureSelector(rad_cfg)
    sel.fit(sub[feat_cols], sub["label"].to_numpy(dtype=np.int64))
    return sel


def compute_gradcampp_roi_faithfulness(
    model: PulmoGraphX,
    patches: torch.Tensor,
    radiomics: torch.Tensor,
    masks: List[np.ndarray],
    device: torch.device,
) -> Dict[str, float]:
    """
    Quantify Grad-CAM++ spatial faithfulness across the test cohort:
      - roi_energy_frac: fraction of positive Grad-CAM++ mass inside (nodule ROI + 3px rim)
      - random_baseline: fraction of image area occupied by that dilated ROI
      - enrichment_ratio: roi_energy_frac / random_baseline (>1.0 = focused on nodule)
    """
    model.eval()
    target_layer = model.get_gradcam_target_layer()
    activations = {}
    gradients = {}

    def fwd_hook(_, __, output):
        activations["act"] = output

    def bwd_hook(_, __, grad_output):
        gradients["grad"] = grad_output[0]

    h_f = target_layer.register_forward_hook(fwd_hook)
    h_b = target_layer.register_full_backward_hook(bwd_hook)

    energy_fracs = []
    area_fracs = []
    enrichments = []

    try:
        for i in range(len(patches)):
            model.zero_grad(set_to_none=True)
            p_i = patches[i : i + 1].to(device)
            r_i = radiomics[i : i + 1].to(device)

            with torch.enable_grad():
                out = model(p_i, r_i, return_details=False)
                score = out["logits"][0, 1]
                score.backward()

            act = activations["act"].detach()[0]   # (C, H', W')
            grad = gradients["grad"].detach()[0]   # (C, H', W')

            # Grad-CAM++ channel weights
            grad2 = grad.pow(2)
            grad3 = grad.pow(3)
            denom = 2.0 * grad2 + (act * grad3).sum(dim=(1, 2), keepdim=True)
            denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
            alpha = grad2 / (denom + 1e-8)
            weights = (alpha * F.relu(grad)).sum(dim=(1, 2), keepdim=True)
            cam = F.relu((weights * act).sum(dim=0))

            cam_up = F.interpolate(
                cam.unsqueeze(0).unsqueeze(0),
                size=masks[i].shape,
                mode="bilinear",
                align_corners=False,
            )[0, 0].cpu().numpy()

            total_energy = float(cam_up.sum())
            if total_energy <= 1e-8:
                continue

            # Include 3-pixel perinodular rim (spiculation / margin boundary)
            roi_rim = binary_dilation(masks[i] > 0, iterations=3)
            area_frac = float(roi_rim.mean())
            if area_frac <= 0.0:
                continue

            roi_energy = float(cam_up[roi_rim].sum() / total_energy)
            energy_fracs.append(roi_energy)
            area_fracs.append(area_frac)
            enrichments.append(roi_energy / area_frac)
    finally:
        h_f.remove()
        h_b.remove()

    return {
        "n_evaluated": len(energy_fracs),
        "mean_roi_energy_frac": float(np.mean(energy_fracs)) if energy_fracs else float("nan"),
        "mean_roi_area_frac": float(np.mean(area_fracs)) if area_fracs else float("nan"),
        "mean_enrichment_ratio": float(np.mean(enrichments)) if enrichments else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Comprehensive PulmoGraph-X robustness, XAI faithfulness & triage suite.")
    parser.add_argument("--dataset-config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--radiomics-config", type=str, default="configs/radiomics.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_gat.yaml")
    parser.add_argument("--mode", type=str, default="hybrid_gat")
    args = parser.parse_args()

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(args.radiomics_config, "r", encoding="utf-8") as f:
        rad_cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    seed = int(model_cfg["experiment"].get("seed", 42))
    seed_everything(seed)
    device = get_device(str(model_cfg["experiment"].get("device", "auto")))

    processed_dir = Path(ds_cfg["dataset"]["processed_dir"])
    radiomics_dir = Path(ds_cfg["dataset"]["radiomics_dir"])
    radiomics_csv = radiomics_dir / "radiomics_selected.csv"
    ckpt_path = Path(model_cfg["experiment"]["checkpoint_dir"]) / f"pulmograph_x_{args.mode}.pt"
    metrics_dir = Path(model_cfg["experiment"]["metrics_dir"])
    exp_dir = Path(model_cfg["experiment"].get("explanations_dir", "outputs/explanations"))
    metrics_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_df, tr_patches, tr_rad, _, feat_names = load_split_tensors(processed_dir, radiomics_csv, "train")
    test_df, te_patches, te_rad, te_coords, _ = load_split_tensors(processed_dir, radiomics_csv, "test")
    y_tr = train_df["label"].to_numpy(dtype=np.int64)
    y_te = test_df["label"].to_numpy(dtype=np.int64)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PulmoGraphX(ckpt["model_cfg"], radiomics_dim=int(ckpt["radiomics_dim"]), mode=args.mode).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if ckpt.get("reference_bank") is not None:
        model.set_reference_bank(ckpt["reference_bank"])
    elif args.mode in ("hybrid_gat", "cnn_gat"):
        model.fit_reference_bank(tr_patches, tr_rad, device=device)

    temperature = float(ckpt.get("temperature", 1.0))
    threshold = float(ckpt.get("best_threshold", 0.50))

    # Fit RF and XGBoost on clean training radiomics for mask-drift comparison
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=seed)
    rf.fit(tr_rad.numpy(), y_tr)

    from xgboost import XGBClassifier

    pos_c, neg_c = max(int(np.sum(y_tr == 1)), 1), max(int(np.sum(y_tr == 0)), 1)
    xgb = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
        scale_pos_weight=neg_c / pos_c, eval_metric="logloss", random_state=seed,
    )
    xgb.fit(tr_rad.numpy(), y_tr)

    selector = load_or_fit_selector(radiomics_dir, train_df, rad_cfg)
    extractor = RadiomicsExtractor(rad_cfg)

    test_patches_np = []
    test_masks_np = []
    for rel_path in test_df["patch_path"]:
        p_np, m_np = load_patch_and_mask(processed_dir, rel_path)
        test_patches_np.append(p_np)
        test_masks_np.append(m_np)

    rows: List[Dict] = []

    # 1. Segmentation Mask Boundary Drift (PulmoGraph-X vs RF vs XGBoost)
    print("\n[1/6] Running Segmentation Mask Boundary Drift (PulmoGraph-X vs RF vs XGBoost)...")
    mask_specs = [("erode", 2), ("erode", 1), ("clean", 0), ("dilate", 1), ("dilate", 2)]
    mask_plot_data = []

    for op, rad_px in mask_specs:
        tag = f"{op}_r{rad_px}" if op != "clean" else "clean"
        if op == "clean":
            pert_rad_np = te_rad.numpy()
        else:
            with tempfile.TemporaryDirectory() as tmp_s:
                tmp_dir = Path(tmp_s)
                (tmp_dir / "patches").mkdir(parents=True, exist_ok=True)
                tmp_rows = []
                for idx in range(len(test_df)):
                    r_meta = test_df.iloc[idx]
                    rel = Path("patches") / f"{r_meta['nodule_id']}.npz"
                    pm = perturb_mask(test_masks_np[idx], op, rad_px)
                    np.savez_compressed(tmp_dir / rel, patch=test_patches_np[idx], mask=pm)
                    tmp_rows.append(
                        {
                            "nodule_id": str(r_meta["nodule_id"]),
                            "patient_id": str(r_meta["patient_id"]),
                            "patch_path": str(rel).replace("\\", "/"),
                        }
                    )
                raw_pert = extractor.extract_dataset(pd.DataFrame(tmp_rows), tmp_dir, show_progress=False)
                raw_pert["nodule_id"] = raw_pert["nodule_id"].astype(str)
                raw_pert = test_df[["nodule_id"]].merge(raw_pert, on="nodule_id", how="left")
                feat_raw = raw_pert.drop(columns=["nodule_id", "patient_id"], errors="ignore")
                pert_rad_np = selector.transform(feat_raw)[feat_names].to_numpy(dtype=np.float32)

        pert_rad_t = torch.tensor(pert_rad_np, dtype=torch.float32)
        logits = predict_logits_4view_tta(model, te_patches, pert_rad_t, te_coords, device)
        probs_pgx = torch.softmax(logits / temperature, dim=-1)[:, 1].numpy()
        probs_rf = rf.predict_proba(pert_rad_np)[:, 1]
        probs_xgb = xgb.predict_proba(pert_rad_np)[:, 1]

        m_pgx = compute_classification_metrics(y_te, probs_pgx, threshold=threshold)
        m_rf = compute_classification_metrics(y_te, probs_rf, threshold=0.50)
        m_xgb = compute_classification_metrics(y_te, probs_xgb, threshold=0.50)

        mask_plot_data.append(
            {"condition": tag, "pgx_auc": m_pgx["roc_auc"], "rf_auc": m_rf["roc_auc"], "xgb_auc": m_xgb["roc_auc"]}
        )
        rows.append(
            {
                "Suite": "Mask Boundary Drift",
                "Condition": tag,
                "PulmoGraphX_Acc": m_pgx["accuracy"],
                "PulmoGraphX_F1": m_pgx["f1"],
                "PulmoGraphX_AUC": m_pgx["roc_auc"],
                "RF_AUC": m_rf["roc_auc"],
                "XGB_AUC": m_xgb["roc_auc"],
                "Notes": "",
            }
        )

    # 2. CT Intensity / Gaussian Noise Sensitivity
    print("[2/6] Running CT Noise & Intensity Perturbation...")
    for sigma in (0.0, 0.02, 0.05, 0.08):
        g = torch.Generator().manual_seed(seed)
        noisy_p = torch.clamp(te_patches + torch.randn(te_patches.shape, generator=g) * sigma, 0.0, 1.0)
        logits = predict_logits_4view_tta(model, noisy_p, te_rad, te_coords, device)
        probs = torch.softmax(logits / temperature, dim=-1)[:, 1].numpy()
        m = compute_classification_metrics(y_te, probs, threshold=threshold)
        rows.append(
            {
                "Suite": "CT Noise",
                "Condition": f"gaussian_std={sigma:.2f}",
                "PulmoGraphX_Acc": m["accuracy"],
                "PulmoGraphX_F1": m["f1"],
                "PulmoGraphX_AUC": m["roc_auc"],
                "RF_AUC": np.nan,
                "XGB_AUC": np.nan,
                "Notes": f"ECE={m['ece']:.3f}",
            }
        )

    # 3. Radiomics Noise & Feature Dropout (+ Modality Gate Balance)
    print("[3/6] Running Radiomics Feature Perturbation & Gate Adaptation...")
    for label, noise_std, drop_frac in [
        ("clean", 0.0, 0.0),
        ("rad_noise_0.25", 0.25, 0.0),
        ("rad_noise_0.50", 0.50, 0.0),
        ("rad_dropout_20pct", 0.0, 0.20),
    ]:
        rng = np.random.default_rng(seed)
        r_pert = te_rad.numpy().copy()
        if noise_std > 0:
            r_pert = r_pert + rng.normal(0.0, noise_std, size=r_pert.shape).astype(np.float32)
        if drop_frac > 0:
            drop_mask = rng.random(r_pert.shape) < drop_frac
            r_pert[drop_mask] = 0.0
        r_t = torch.tensor(r_pert, dtype=torch.float32)
        with torch.no_grad():
            det = model(te_patches.to(device), r_t.to(device), return_details=True)
            vis_gate = float(det["modality_gate"].mean().item()) if "modality_gate" in det else float("nan")
        logits = predict_logits_4view_tta(model, te_patches, r_t, te_coords, device)
        probs = torch.softmax(logits / temperature, dim=-1)[:, 1].numpy()
        m = compute_classification_metrics(y_te, probs, threshold=threshold)
        rows.append(
            {
                "Suite": "Radiomics Perturbation",
                "Condition": label,
                "PulmoGraphX_Acc": m["accuracy"],
                "PulmoGraphX_F1": m["f1"],
                "PulmoGraphX_AUC": m["roc_auc"],
                "RF_AUC": compute_classification_metrics(y_te, rf.predict_proba(r_pert)[:, 1])["roc_auc"],
                "XGB_AUC": compute_classification_metrics(y_te, xgb.predict_proba(r_pert)[:, 1])["roc_auc"],
                "Notes": f"visual_gate={vis_gate:.3f}",
            }
        )

    # 4. Graph Topology Sensitivity (k-neighbors sweep on Inductive Reference Bank)
    print("[4/6] Running Graph k-Neighbors Sensitivity...")
    if model.graph_builder is not None:
        orig_k = model.graph_builder.k_neighbors
        for k_val in (2, 4, 6, 8, 12):
            model.graph_builder.k_neighbors = k_val
            logits = predict_logits_4view_tta(model, te_patches, te_rad, te_coords, device)
            probs = torch.softmax(logits / temperature, dim=-1)[:, 1].numpy()
            m = compute_classification_metrics(y_te, probs, threshold=threshold)
            rows.append(
                {
                    "Suite": "Graph Topology",
                    "Condition": f"k_neighbors={k_val}",
                    "PulmoGraphX_Acc": m["accuracy"],
                    "PulmoGraphX_F1": m["f1"],
                    "PulmoGraphX_AUC": m["roc_auc"],
                    "RF_AUC": np.nan,
                    "XGB_AUC": np.nan,
                    "Notes": "inductive_ref_bank",
                }
            )
        model.graph_builder.k_neighbors = orig_k

    # 5. Selective Triage Risk-Coverage Curve (Calibrated MC-Dropout)
    print("[5/6] Computing Selective Triage Risk-Coverage Curve...")
    mc_out = estimate_mc_dropout_uncertainty(
        model=model,
        patches=te_patches,
        radiomics=te_rad,
        coords=te_coords,
        device=device,
        mc_passes=int(model_cfg["uncertainty"].get("mc_dropout_passes", 25)),
        entropy_threshold=float(model_cfg["uncertainty"].get("entropy_threshold", 0.75)),
        temperature=temperature,
        decision_threshold=threshold,
    )
    te_logits = predict_logits_4view_tta(model, te_patches, te_rad, te_coords, device)
    te_probs = torch.softmax(te_logits / temperature, dim=-1)[:, 1].numpy()
    rc = compute_risk_coverage_curve(
        y_true=y_te,
        probs=te_probs,
        uncertainty_scores=mc_out["predictive_entropy"],
        threshold=threshold,
    )
    rc_df = pd.DataFrame(rc["curve"])
    rc_df.to_csv(metrics_dir / "risk_coverage_curve.csv", index=False)

    # 6. Quantitative Grad-CAM++ ROI-Energy Faithfulness + Inductive Ego-Network Export
    print("[6/6] Computing Grad-CAM++ ROI-Energy Faithfulness & Saving Ego-Network...")
    gc_stats = compute_gradcampp_roi_faithfulness(model, te_patches, te_rad, test_masks_np, device)

    with torch.no_grad():
        det_full = model(te_patches.to(device), te_rad.to(device), return_details=True)
    top_idx = int(np.argmax(te_probs))
    nb_df, self_a = extract_top_k_gat_neighbors(
        det_full, test_df, target_idx=top_idx, top_k=5, ref_df=train_df
    )
    ego_path = exp_dir / f"inductive_ego_network_{test_df.iloc[top_idx]['nodule_id']}.png"
    save_gat_ego_graph_plot(
        target_nodule_id=str(test_df.iloc[top_idx]["nodule_id"]),
        target_prob=float(te_probs[top_idx]),
        neighbors_df=nb_df,
        self_attn=self_a,
        output_path=ego_path,
    )

    # Save summary table & 2-panel plot
    rob_df = pd.DataFrame(rows)
    rob_csv = metrics_dir / "robustness_suite_summary.csv"
    rob_df.to_csv(rob_csv, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    mp = pd.DataFrame(mask_plot_data)
    x = np.arange(len(mp))
    axes[0].plot(x, mp["pgx_auc"], marker="o", linewidth=2.5, label="Proposed PulmoGraph-X")
    axes[0].plot(x, mp["xgb_auc"], marker="s", linestyle="--", label="XGBoost")
    axes[0].plot(x, mp["rf_auc"], marker="^", linestyle=":", label="Random Forest")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mp["condition"])
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Segmentation Mask Boundary-Drift Robustness", fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(rc_df["coverage"] * 100, rc_df["retained_accuracy"] * 100, marker="o", linewidth=2.5, color="#1f77b4")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Coverage Retained (%) — Deferring Highest-Entropy Cases ->")
    axes[1].set_ylabel("Retained Accuracy (%)")
    axes[1].set_title(
        f"Selective Triage Risk-Coverage (Error-Detection AUROC={rc['error_detection_auroc']:.3f})",
        fontweight="bold",
    )
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plot_path = metrics_dir / "robustness_and_triage_curves.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)

    print("\n================ ROBUSTNESS SUITE SUMMARY ================")
    print(rob_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n================ SELECTIVE TRIAGE (Error-Detection AUROC={rc['error_detection_auroc']:.4f}) ================")
    print(rc_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(
        f"\n================ GRAD-CAM++ QUANTITATIVE FAITHFULNESS (N={gc_stats['n_evaluated']}) ================\n"
        f"Mean ROI+Rim Energy = {gc_stats['mean_roi_energy_frac']*100:.1f}% vs. "
        f"Random Area Baseline = {gc_stats['mean_roi_area_frac']*100:.1f}% "
        f"(Enrichment Ratio = {gc_stats['mean_enrichment_ratio']:.2f}x)"
    )
    print(f"\nSaved -> {rob_csv}, {metrics_dir / 'risk_coverage_curve.csv'}, {plot_path}, {ego_path}")


if __name__ == "__main__":
    main()