from typing import Any, Dict, List, Optional
import numpy as np
import torch

from src.utils.metrics import compute_predictive_entropy


def summarize_uncertainty_from_samples(
    prob_samples: np.ndarray,
    entropy_threshold: float = 0.45,
    std_threshold: float = 0.12,
) -> Dict[str, Any]:
    """
    Summarize predictive uncertainty from T stochastic/ensemble forward passes.
    Args:
        prob_samples: array of shape (T, N) with malignant probabilities in [0, 1].
    Returns:
        Dictionary of per-nodule mean prob, MC std, total entropy, mutual information,
        triage flags, and human-readable clinical doubt rationales.
    """
    samples = np.clip(np.asarray(prob_samples, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if samples.ndim == 1:
        samples = samples[None, :]

    mean_probs = samples.mean(axis=0)
    std_probs = samples.std(axis=0)

    # Total predictive uncertainty: H(E[p]) normalized to [0, 1]
    total_entropy = compute_predictive_entropy(mean_probs, normalize=True)

    # Expected aleatoric entropy: E[H(p)] normalized to [0, 1]
    per_pass_entropy = compute_predictive_entropy(samples, normalize=True)
    aleatoric_entropy = per_pass_entropy.mean(axis=0)

    # Epistemic uncertainty (Mutual Information / BALD): H(E[p]) - E[H(p)]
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
            direction = "malignant" if p >= 0.5 else "benign"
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
    patches: torch.Tensor,
    radiomics: torch.Tensor,
    coords: Optional[torch.Tensor],
    device: torch.device,
    mc_passes: int = 25,
    entropy_threshold: float = 0.45,
    std_threshold: float = 0.12,
) -> Dict[str, Any]:
    """Run T Monte Carlo Dropout passes through PulmoGraphX and return triage summary."""
    patches_d = patches.to(device)
    rad_d = radiomics.to(device)
    coords_d = coords.to(device) if coords is not None else None

    model.enable_mc_dropout()
    samples = []
    for _ in range(max(1, int(mc_passes))):
        out = model(patches_d, rad_d, coords_d, return_details=False)
        probs = torch.softmax(out["logits"], dim=-1)[:, 1].cpu().numpy()
        samples.append(probs)
    model.eval()

    return summarize_uncertainty_from_samples(
        prob_samples=np.stack(samples, axis=0),
        entropy_threshold=entropy_threshold,
        std_threshold=std_threshold,
    )