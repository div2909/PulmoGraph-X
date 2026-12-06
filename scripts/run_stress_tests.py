import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ct_loader import load_patch_and_mask
from src.explainability.gradcam import NoduleGradCAM, save_gradcam_figure
from src.explainability.graph_attention import (
    extract_top_k_gat_neighbors,
    format_gat_attention_summary,
    save_gat_attention_plot,
)
from src.explainability.shap_explainer import RadiomicsSHAPExplainer, save_local_shap_plot
from src.explainability.uncertainty import estimate_mc_dropout_uncertainty
from src.models.pulmograph_x import PulmoGraphX
from src.radiomics.extractor import RadiomicsExtractor
from src.radiomics.selector import RadiomicsFeatureSelector
from src.training.evaluate import evaluate_model_on_split
from src.training.train import load_split_tensors
from src.utils.seed import get_device, seed_everything

# Keep PyRadiomics quiet during batch perturbation runs
logging.getLogger("radiomics").setLevel(logging.CRITICAL)
try:
    import radiomics as pyrad_pkg
    pyrad_pkg.setVerbosity(60)
except Exception:
    pass


def load_trained_model(ckpt_path: Path, device: torch.device) -> PulmoGraphX:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PulmoGraphX(ckpt["model_cfg"], radiomics_dim=int(ckpt["radiomics_dim"]), mode=ckpt["mode"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def plot_boundary_stress(boundary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot ROC-AUC and Accuracy under mask erosion/dilation perturbations across modes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cond_order = ["erode_r2", "erode_r1", "clean", "dilate_r1", "dilate_r2"]
    conds = [c for c in cond_order if c in boundary_df["perturbation"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for metric, ax, title in [
        ("roc_auc", axes[0], "ROC-AUC Under Mask Boundary Drift"),
        ("accuracy", axes[1], "Accuracy Under Mask Boundary Drift"),
    ]:
        for mode in boundary_df["mode"].unique():
            sub = boundary_df[boundary_df["mode"] == mode].set_index("perturbation").reindex(conds)
            ax.plot(conds, sub[metric].values, marker="o", linewidth=2.0, label=mode)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Segmentation Mask Perturbation")
        ax.set_ylabel(metric.upper())
        ax.set_ylim(0.0, 1.05)
        ax.legend()
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mask perturbation stress tests, borderline eval & sample explanations.")
    parser.add_argument("--dataset-config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--radiomics-config", type=str, default="configs/radiomics.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_gat.yaml")
    parser.add_argument("--modes", nargs="+", default=["radiomics_only", "cnn_only", "hybrid_gat"])
    parser.add_argument("--mc-passes", type=int, default=None)
    args = parser.parse_args()

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(args.radiomics_config, "r", encoding="utf-8") as f:
        rad_cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    seed_everything(int(model_cfg["experiment"].get("seed", 42)))
    device = get_device(str(model_cfg["experiment"].get("device", "auto")))

    processed_dir = Path(ds_cfg["dataset"]["processed_dir"])
    radiomics_dir = Path(ds_cfg["dataset"]["radiomics_dir"])
    ckpt_dir = Path(model_cfg["experiment"]["checkpoint_dir"])
    metrics_dir = Path(model_cfg["experiment"]["metrics_dir"])
    expl_dir = Path(model_cfg["experiment"]["explanations_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    expl_dir.mkdir(parents=True, exist_ok=True)

    unc_cfg = model_cfg["uncertainty"]
    split_cfg = ds_cfg["splits"]
    mc_passes = int(args.mc_passes or unc_cfg.get("mc_dropout_passes", 25))
    ent_thresh = float(unc_cfg.get("entropy_threshold", 0.45))

    # Load clean splits + frozen train-only selector
    radiomics_csv = radiomics_dir / "radiomics_selected.csv"
    train_df, _, tr_rad, _, feature_names = load_split_tensors(processed_dir, radiomics_csv, "train")
    test_df, te_patches, te_rad_clean, te_coords, _ = load_split_tensors(processed_dir, radiomics_csv, "test")
    selector = RadiomicsFeatureSelector.load(radiomics_dir / "radiomics_selector.joblib")
    extractor = RadiomicsExtractor(rad_cfg)

    # Load available checkpoints
    models: Dict[str, PulmoGraphX] = {}
    for mode in args.modes:
        ckpt_path = ckpt_dir / f"pulmograph_x_{mode}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_path}. Run scripts/run_training.py first.")
        models[mode] = load_trained_model(ckpt_path, device)

    # 1. Segmentation Mask Erosion/Dilation Perturbation Stress Test
    perturbations = [
        ("clean", "none", 0),
        ("erode_r1", "erode", 1),
        ("erode_r2", "erode", 2),
        ("dilate_r1", "dilate", 1),
        ("dilate_r2", "dilate", 2),
    ]

    boundary_rows: List[Dict] = []
    borderline_rows: List[Dict] = []

    print("\n=== Running Mask Boundary Perturbation & Borderline Stress Tests ===")
    for tag, p_mode, p_rad in perturbations:
        if tag == "clean":
            te_rad = te_rad_clean
        else:
            raw_pert = extractor.extract_dataset(
                test_df,
                processed_dir,
                perturb_mode=p_mode,
                perturb_radius=p_rad,
                show_progress=False,
            )
            raw_feat_cols = [c for c in raw_pert.columns if c not in ("nodule_id", "patient_id")]
            # Transform strictly with frozen train-fit selector (zero leakage)
            sel_pert = selector.transform(raw_pert[raw_feat_cols])
            te_rad = torch.tensor(sel_pert[feature_names].values, dtype=torch.float32)

        for mode, model in models.items():
            report, _ = evaluate_model_on_split(
                model=model,
                split_df=test_df,
                patches=te_patches,
                radiomics=te_rad,
                coords=te_coords,
                device=device,
                mc_passes=mc_passes,
                entropy_threshold=ent_thresh,
                rating_col=split_cfg["rating_col"],
                borderline_low=float(split_cfg["borderline_low"]),
                borderline_high=float(split_cfg["borderline_high"]),
            )
            ov = report["overall"]
            boundary_rows.append(
                {
                    "mode": mode,
                    "perturbation": tag,
                    "roc_auc": ov["roc_auc"],
                    "accuracy": ov["accuracy"],
                    "sensitivity": ov["sensitivity"],
                    "specificity": ov["specificity"],
                    "f1": ov["f1"],
                    "ece": ov["ece"],
                    "uncertain_frac": report["uncertain_fraction"],
                }
            )

            # Record detailed cohort breakdown on the clean test set
            if tag == "clean":
                for cohort_name in ("all", "clear_only", "borderline", "subsolid_mimics"):
                    key = "overall" if cohort_name == "all" else cohort_name
                    if key in report:
                        m = report[key]
                        borderline_rows.append(
                            {
                                "mode": mode,
                                "cohort": cohort_name,
                                "count": m["count"],
                                "roc_auc": m["roc_auc"],
                                "accuracy": m["accuracy"],
                                "f1": m["f1"],
                                "ece": m["ece"],
                                "mean_entropy": m["mean_entropy"],
                            }
                        )

    boundary_df = pd.DataFrame(boundary_rows)
    # Add AUC delta relative to clean baseline per mode
    clean_aucs = boundary_df[boundary_df["perturbation"] == "clean"].set_index("mode")["roc_auc"].to_dict()
    boundary_df["auc_delta_vs_clean"] = boundary_df.apply(
        lambda r: r["roc_auc"] - clean_aucs.get(r["mode"], np.nan), axis=1
    )
    boundary_df.to_csv(metrics_dir / "stress_test_boundary.csv", index=False)

    borderline_df = pd.DataFrame(borderline_rows)
    borderline_df.to_csv(metrics_dir / "stress_test_borderline.csv", index=False)

    plot_boundary_stress(boundary_df, metrics_dir / "stress_test_boundary.png")

    print("\n--- Mask Boundary Perturbation Results ---")
    print(boundary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- Clear vs. Borderline (~3) vs. Subsolid Cohort Breakdown ---")
    print(borderline_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 2. Generate Unified Multi-Modal Explanation Artifacts for hybrid_gat
    if "hybrid_gat" in models:
        print("\n=== Generating Sample Multi-Modal Explanations (hybrid_gat) ===")
        hybrid = models["hybrid_gat"]
        unc_summary = estimate_mc_dropout_uncertainty(
            model=hybrid,
            patches=te_patches,
            radiomics=te_rad_clean,
            coords=te_coords,
            device=device,
            mc_passes=mc_passes,
            entropy_threshold=ent_thresh,
        )
        with torch.no_grad():
            det_out = hybrid(
                te_patches.to(device),
                te_rad_clean.to(device),
                te_coords.to(device),
                return_details=True,
            )

        # Pick 2 representative test cases: highest-confidence malignant & a borderline/uncertain case
        probs = unc_summary["mean_probs"]
        ents = unc_summary["predictive_entropy"]
        high_risk_idx = int(np.argmax(probs))

        borderline_mask = (test_df[split_cfg["rating_col"]] >= split_cfg["borderline_low"]) & (
            test_df[split_cfg["rating_col"]] <= split_cfg["borderline_high"]
        )
        if borderline_mask.any():
            bl_indices = np.where(borderline_mask.values)[0]
            uncertain_idx = int(bl_indices[np.argmax(ents[bl_indices])])
        else:
            uncertain_idx = int(np.argmax(ents))

        sample_indices = list(dict.fromkeys([high_risk_idx, uncertain_idx]))

        gradcam = NoduleGradCAM(hybrid)
        shap_exp = RadiomicsSHAPExplainer(
            model=hybrid,
            feature_names=feature_names,
            background_radiomics=tr_rad.numpy(),
            device=device,
        )

        case_reports = []
        for idx in sample_indices:
            row = test_df.iloc[idx]
            nod_id = str(row["nodule_id"])
            patch_np, mask_np = load_patch_and_mask(processed_dir, row["patch_path"])

            # (a) Grad-CAM++
            cam = gradcam.generate(
                patches=te_patches,
                radiomics=te_rad_clean,
                coords=te_coords,
                target_idx=idx,
                target_class=1,
                method="gradcam++",
                device=device,
            )
            save_gradcam_figure(
                patch=patch_np,
                mask=mask_np,
                cam=cam,
                output_path=expl_dir / f"{nod_id}_gradcam.png",
                title=f"{nod_id} | P(Mal)={probs[idx]:.2f} | {unc_summary['triage_flags'][idx]}",
            )

            # (b) Local SHAP on selected radiomics
            shap_df, base_val = shap_exp.explain_local(
                patches=te_patches,
                cohort_radiomics=te_rad_clean,
                coords=te_coords,
                target_idx=idx,
                nsamples=80,
            )
            shap_df.to_csv(expl_dir / f"{nod_id}_shap.csv", index=False)
            save_local_shap_plot(
                shap_df=shap_df,
                output_path=expl_dir / f"{nod_id}_shap.png",
                top_k=10,
                title=f"{nod_id} Local SHAP (Base={base_val:.2f} -> P={probs[idx]:.2f})",
            )

            # (c) GAT Neighbor Attention
            neighbors_df, self_attn = extract_top_k_gat_neighbors(
                details=det_out,
                cohort_df=test_df,
                target_idx=idx,
                top_k=5,
                cohort_probs=probs,
            )
            gate_val = float(det_out["modality_gate"][idx].mean().item())
            gat_text = format_gat_attention_summary(nod_id, neighbors_df, self_attn, mean_visual_gate=gate_val)
            save_gat_attention_plot(
                neighbors_df=neighbors_df,
                self_attn=self_attn,
                output_path=expl_dir / f"{nod_id}_gat_attention.png",
                title=f"{nod_id} GAT Neighbor Attention",
            )

            case_summary = {
                "disclaimer": "Clinical decision-support and triage aid ONLY — never an autonomous medical diagnosis.",
                "nodule_id": nod_id,
                "patient_id": str(row["patient_id"]),
                "true_label": int(row["label"]),
                "malignancy_rating": float(row[split_cfg["rating_col"]]),
                "prob_malignant": float(probs[idx]),
                "mc_std": float(unc_summary["std_probs"][idx]),
                "predictive_entropy": float(ents[idx]),
                "epistemic_mi": float(unc_summary["epistemic_mi"][idx]),
                "triage_flag": unc_summary["triage_flags"][idx],
                "uncertainty_rationale": unc_summary["rationales"][idx],
                "visual_gate_weight": gate_val,
                "top_5_shap_features": shap_df.head(5).to_dict(orient="records"),
                "gat_summary": gat_text,
            }
            case_reports.append(case_summary)
            print(f"\n[{nod_id}] {case_summary['triage_flag']} | P(Mal)={probs[idx]:.3f} | Entropy={ents[idx]:.3f}")
            print(gat_text)

        with open(expl_dir / "sample_case_explanations.json", "w", encoding="utf-8") as f:
            json.dump(case_reports, f, indent=2)
        print(f"\nSaved explainability artifacts to: {expl_dir.resolve()}")


if __name__ == "__main__":
    main()