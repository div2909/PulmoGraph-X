from pathlib import Path
from typing import Any, Dict, List, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from src.utils.metrics import compute_classification_metrics, compute_predictive_entropy
from src.utils.perturbations import split_borderline_cohorts


@torch.no_grad()
def predict_cohort(
    model: torch.nn.Module,
    patches: torch.Tensor,
    radiomics: torch.Tensor,
    coords: torch.Tensor,
    device: torch.device,
    mc_passes: int = 25,
    entropy_threshold: float = 0.45,
) -> Dict[str, Any]:
    """
    Run deterministic inference + Monte Carlo Dropout uncertainty estimation on a cohort.
    Returns mean malignant probabilities, MC std, normalized predictive entropy, and review flags.
    """
    patches_d = patches.to(device)
    rad_d = radiomics.to(device)
    coords_d = coords.to(device)

    # 1. Deterministic eval pass (also captures graph / attention if hybrid_gat)
    model.eval()
    det_out = model(patches_d, rad_d, coords_d, return_details=True)
    det_probs = torch.softmax(det_out["logits"], dim=-1)[:, 1].cpu().numpy()

    # 2. MC-dropout passes (BatchNorm stays frozen; Dropout stays active)
    if mc_passes > 1:
        model.enable_mc_dropout()
        mc_samples = []
        for _ in range(mc_passes):
            out = model(patches_d, rad_d, coords_d, return_details=False)
            probs = torch.softmax(out["logits"], dim=-1)[:, 1].cpu().numpy()
            mc_samples.append(probs)
        model.eval()

        mc_stack = np.stack(mc_samples, axis=0)  # (T, N)
        mean_probs = mc_stack.mean(axis=0)
        std_probs = mc_stack.std(axis=0)
    else:
        mean_probs = det_probs
        std_probs = np.zeros_like(det_probs)

    entropies = compute_predictive_entropy(mean_probs, normalize=True)
    review_flags = np.where(
        entropies >= entropy_threshold,
        "Review Recommended — High Uncertainty",
        "High Confidence",
    )

    return {
        "det_probs": det_probs,
        "mean_probs": mean_probs,
        "std_probs": std_probs,
        "entropies": entropies,
        "review_flags": review_flags,
        "details": det_out,
    }


def evaluate_model_on_split(
    model: torch.nn.Module,
    split_df: pd.DataFrame,
    patches: torch.Tensor,
    radiomics: torch.Tensor,
    coords: torch.Tensor,
    device: torch.device,
    mc_passes: int = 25,
    entropy_threshold: float = 0.45,
    rating_col: str = "malignancy_rating",
    borderline_low: float = 2.5,
    borderline_high: float = 3.5,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Evaluate model on a split and break down performance across:
      - overall cohort
      - high-confidence vs. high-uncertainty subsets
      - clear benign/malignant vs. borderline (malignancy ~ 3) subsets
    """
    preds = predict_cohort(
        model=model,
        patches=patches,
        radiomics=radiomics,
        coords=coords,
        device=device,
        mc_passes=mc_passes,
        entropy_threshold=entropy_threshold,
    )

    y_true = split_df["label"].values.astype(np.int64)
    y_prob = preds["mean_probs"]
    entropies = preds["entropies"]

    pred_df = split_df[["nodule_id", "patient_id", "label"]].copy().reset_index(drop=True)
    if rating_col in split_df.columns:
        pred_df[rating_col] = split_df[rating_col].values
    if "is_subsolid" in split_df.columns:
        pred_df["is_subsolid"] = split_df["is_subsolid"].values

    pred_df["prob_malignant"] = y_prob
    pred_df["prob_det"] = preds["det_probs"]
    pred_df["mc_std"] = preds["std_probs"]
    pred_df["predictive_entropy"] = entropies
    pred_df["pred_label"] = (y_prob >= 0.5).astype(int)
    pred_df["triage_flag"] = preds["review_flags"]

    high_conf_mask = entropies < entropy_threshold
    uncertain_mask = ~high_conf_mask

    report: Dict[str, Any] = {
        "overall": compute_classification_metrics(y_true, y_prob),
        "high_confidence": compute_classification_metrics(y_true[high_conf_mask], y_prob[high_conf_mask]),
        "high_uncertainty": compute_classification_metrics(y_true[uncertain_mask], y_prob[uncertain_mask]),
        "uncertain_fraction": float(np.mean(uncertain_mask)) if len(uncertain_mask) > 0 else 0.0,
    }

    if rating_col in pred_df.columns:
        cohorts = split_borderline_cohorts(
            pred_df,
            rating_col=rating_col,
            low=borderline_low,
            high=borderline_high,
        )
        report["clear_only"] = compute_classification_metrics(
            cohorts["clear_only"]["label"].values,
            cohorts["clear_only"]["prob_malignant"].values,
        )
        report["borderline"] = compute_classification_metrics(
            cohorts["borderline"]["label"].values,
            cohorts["borderline"]["prob_malignant"].values,
        )
        if "subsolid_mimics" in cohorts:
            report["subsolid_mimics"] = compute_classification_metrics(
                cohorts["subsolid_mimics"]["label"].values,
                cohorts["subsolid_mimics"]["prob_malignant"].values,
            )

    return report, pred_df


def plot_ablation_curves(
    mode_predictions: Dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    """Save side-by-side ROC and Calibration Reliability plots for ablation comparison."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: ROC Curves
    ax_roc = axes[0]
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    for mode, df in mode_predictions.items():
        y_true = df["label"].values
        y_prob = df["prob_malignant"].values
        if len(np.unique(y_true)) == 2:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc_val = compute_classification_metrics(y_true, y_prob)["roc_auc"]
            ax_roc.plot(fpr, tpr, linewidth=2.0, label=f"{mode} (AUC={auc_val:.3f})")
    ax_roc.set_title("ROC Curve — Model Ablation Comparison")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.25)

    # Right: Reliability / Calibration Curve
    ax_cal = axes[1]
    ax_cal.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    for mode, df in mode_predictions.items():
        y_true = df["label"].values
        y_prob = df["prob_malignant"].values
        n_bins = min(6, max(2, len(y_true) // 4))
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
        ece_val = compute_classification_metrics(y_true, y_prob)["ece"]
        ax_cal.plot(prob_pred, prob_true, marker="o", linewidth=2.0, label=f"{mode} (ECE={ece_val:.3f})")
    ax_cal.set_title("Calibration Reliability Diagram")
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed Malignant Fraction")
    ax_cal.legend(loc="lower right")
    ax_cal.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)