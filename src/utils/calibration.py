from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, fbeta_score, precision_score, recall_score


def augment_ct_batch(patches: torch.Tensor, noise_std: float = 0.015) -> torch.Tensor:
    """
    Independent per-sample train-only spatial & intensity augmentation for 2.5D CT patches (B, C, H, W).
    """
    x = patches.clone()
    bsz = x.shape[0]
    device = x.device

    h_mask = torch.rand(bsz, device=device) < 0.5
    if h_mask.any():
        x[h_mask] = torch.flip(x[h_mask], dims=[-1])

    v_mask = torch.rand(bsz, device=device) < 0.5
    if v_mask.any():
        x[v_mask] = torch.flip(x[v_mask], dims=[-2])

    rot_k = torch.randint(0, 4, (bsz,), device=device)
    for k in (1, 2, 3):
        r_mask = rot_k == k
        if r_mask.any():
            x[r_mask] = torch.rot90(x[r_mask], k=k, dims=[-2, -1])

    if noise_std > 0:
        x = torch.clamp(x + torch.randn_like(x) * noise_std, 0.0, 1.0)
    return x


def fit_temperature(val_logits: torch.Tensor, val_y: np.ndarray) -> float:
    """Fit post-hoc temperature scaling scalar T > 0 strictly on validation logits."""
    logits = val_logits.detach().cpu().float()
    targets = torch.tensor(val_y, dtype=torch.long)

    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.5, 3.0, 51):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def tune_validation_threshold(
    val_y: np.ndarray,
    val_probs: np.ndarray,
    criterion: str = "f1",
    beta: float = 0.7,
) -> Tuple[float, Dict[str, float]]:
    """
    Select decision threshold strictly on validation predictions.
    When an interval of thresholds ties for the optimal score, picks the plateau
    midpoint (closest to 0.50 on discrete ties) to avoid left-edge false-positive bias.
    """
    y_true = np.asarray(val_y, dtype=np.int64)
    probs = np.asarray(val_probs, dtype=np.float64)

    candidates = []
    for t in np.linspace(0.30, 0.70, 81):
        y_pred = (probs >= t).astype(np.int64)
        if len(np.unique(y_pred)) < 2:
            continue

        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        spec = float(np.mean(y_pred[y_true == 0] == 0)) if np.any(y_true == 0) else 0.0

        if criterion == "youden":
            obj = rec + spec - 1.0
        elif criterion == "fbeta":
            fb = float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))
            obj = 0.50 * fb + 0.50 * acc
        else:  # 'f1'
            obj = float(fbeta_score(y_true, y_pred, beta=1.0, zero_division=0))

        candidates.append((float(round(t, 4)), obj, acc, prec, rec, spec))

    if not candidates:
        return 0.50, {}

    max_obj = max(c[1] for c in candidates)
    top_obj = [c for c in candidates if abs(c[1] - max_obj) <= 1e-6]

    max_acc = max(c[2] for c in top_obj)
    plateau = [c for c in top_obj if abs(c[2] - max_acc) <= 1e-6]

    # Pick the midpoint of the optimal validation plateau (maximum margin)
    plateau_ts = [c[0] for c in plateau]
    mid_t = 0.5 * (min(plateau_ts) + max(plateau_ts))
    chosen = min(plateau, key=lambda c: (abs(c[0] - mid_t), abs(c[0] - 0.50)))

    best_thresh, obj, acc, prec, rec, spec = chosen
    return best_thresh, {
        "val_objective": obj,
        "val_accuracy": acc,
        "val_precision": prec,
        "val_recall": rec,
        "val_specificity": spec,
    }

    return best_thresh, best_stats


def tune_precision_accuracy_threshold(
    val_y: np.ndarray,
    val_probs: np.ndarray,
    beta: float = 0.7,
) -> Tuple[float, Dict[str, float]]:
    """Backward-compatible wrapper around tune_validation_threshold(..., criterion='fbeta')."""
    return tune_validation_threshold(val_y, val_probs, criterion="fbeta", beta=beta)


@torch.no_grad()
def predict_logits_4view_tta(
    model: torch.nn.Module,
    patches: torch.Tensor,
    radiomics: Optional[torch.Tensor],
    coords: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """4-view Test-Time Augmentation (orig, hflip, vflip, rot90) averaged in logit space."""
    model.eval()
    rad_d = radiomics.to(device) if radiomics is not None else None
    coords_d = coords.to(device) if coords is not None else None

    if getattr(model, "mode", "") == "radiomics_only":
        return model(None, rad_d, coords_d, return_details=False)["logits"].cpu()

    p_d = patches.to(device)
    views = [
        p_d,
        torch.flip(p_d, dims=[-1]),
        torch.flip(p_d, dims=[-2]),
        torch.rot90(p_d, k=1, dims=[-2, -1]),
    ]
    logits_sum = None
    for v in views:
        out = model(v, rad_d, coords_d, return_details=False)["logits"]
        logits_sum = out if logits_sum is None else (logits_sum + out)
    return (logits_sum / float(len(views))).cpu()