from typing import Any, Dict, List, Optional
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.utils.metrics import compute_predictive_entropy


def summarize_uncertainty_from_samples(
    prob_samples: np.ndarray,
    entropy_threshold: float = 0.45,
    std_threshold: float = 0.12,
    decision_threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Summarize predictive uncertainty from T stochastic/ensemble forward passes.
    Args:
        prob_samples: array of shape (T, N) with calibrated malignant probabilities in [0, 1].
    """
    samples = np.clip(np.asarray(prob_samples, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if samples.ndim == 1:
        samples = samples[None, :]

    mean_probs = samples.mean(axis=0)
    std_probs = samples.std(axis=0)

    total_entropy = compute_predictive_entropy(mean_probs, normalize=True)
    per_pass_entropy = compute_predictive_entropy(samples, normalize=True)
    aleatoric_entropy = per_pass_entropy.mean(axis=0)
    epistemic_mi = np.maximum(0.0, total_entropy - aleatoric_entropy)

    flags: List[str] = []
    reasons: List[str] = []

    for p, sd, ent, mi in zip(mean_probs, std_probs, total_entropy, epistemic_mi):
        high_ent = ent >= entropy_threshold
        high_var = sd >= std_threshold

        if high_ent or high_var:
            flags.append("Review Recommended — High Uncertainty")
            parts = []
            if high_ent:
                parts.append(f"near decision boundary (prob={p:.2f}, entropy={ent:.2f} >= {entropy_threshold:.2f})")
            if high_var:
                parts.append(f"elevated MC-dropout epistemic spread (std={sd:.2f}, MI={mi:.2f})")
            reasons.append("Flagged due to " + " and ".join(parts) + ".")
        else:
            flags.append("High Confidence")
            direction = "malignant" if p >= decision_threshold else "benign"
            reasons.append(
                f"Consistent {direction} consensus across stochastic passes "
                f"(prob={p:.2f}, entropy={ent:.2f}, std={sd:.2f})."
            )

    return {
        "mean_probs": mean_probs,
        "std_probs": std_probs,
        "predictive_entropy": total_entropy,
        "aleatoric_entropy": aleatoric_entropy,
        "epistemic_mi": epistemic_mi,
        "triage_flags": flags,
        "rationales": reasons,
    }


@torch.no_grad()
def estimate_mc_dropout_uncertainty(
    model: torch.nn.Module,
    patches: Optional[torch.Tensor],
    radiomics: Optional[torch.Tensor],
    coords: Optional[torch.Tensor],
    device: torch.device,
    mc_passes: int = 25,
    entropy_threshold: float = 0.45,
    std_threshold: float = 0.12,
    temperature: float = 1.0,
    decision_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Run T temperature-scaled Monte Carlo Dropout passes through PulmoGraphX."""
    patches_d = patches.to(device) if patches is not None else None
    rad_d = radiomics.to(device) if radiomics is not None else None
    coords_d = coords.to(device) if coords is not None else None
    temp = max(float(temperature), 1e-4)

    model.enable_mc_dropout()
    samples = []
    for _ in range(max(1, int(mc_passes))):
        out = model(patches_d, rad_d, coords_d, return_details=False)
        probs = torch.softmax(out["logits"] / temp, dim=-1)[:, 1].cpu().numpy()
        samples.append(probs)
    model.eval()

    return summarize_uncertainty_from_samples(
        prob_samples=np.stack(samples, axis=0),
        entropy_threshold=entropy_threshold,
        std_threshold=std_threshold,
        decision_threshold=decision_threshold,
    )


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty_scores: np.ndarray,
    threshold: float = 0.50,
    coverages: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Evaluate selective triage: sort cases from lowest to highest uncertainty and compute
    retained accuracy/error-rate at each coverage level + error-detection AUROC.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    unc = np.asarray(uncertainty_scores, dtype=np.float64)
    preds = (probs >= threshold).astype(np.int64)
    errors = (preds != y_true).astype(np.int64)

    if len(y_true) == 0:
        return {"error_detection_auroc": float("nan"), "curve": []}

    err_auroc = float(roc_auc_score(errors, unc)) if len(np.unique(errors)) == 2 else float("nan")
    order = np.argsort(unc)  # most confident first
    cov_grid = coverages or [1.0, 0.90, 0.80, 0.70, 0.60, 0.50]

    curve = []
    n = len(y_true)
    for cov in cov_grid:
        k = max(1, int(round(cov * n)))
        keep = order[:k]
        acc = float(np.mean(preds[keep] == y_true[keep]))
        curve.append(
            {
                "coverage": round(k / n, 3),
                "retained_count": k,
                "deferred_count": n - k,
                "retained_accuracy": acc,
                "selective_risk": 1.0 - acc,
                "max_retained_uncertainty": float(unc[keep[-1]]),
            }
        )

    return {"error_detection_auroc": err_auroc, "curve": curve}