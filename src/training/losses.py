from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss for imbalanced pulmonary nodule classification:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.long()
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss).clamp(min=1e-7, max=1.0)
        focal_term = (1.0 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * focal_term * ce_loss
        else:
            loss = focal_term * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def compute_class_weights(y_train: np.ndarray) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights [w_benign, w_malignant]."""
    y = np.asarray(y_train, dtype=np.int64)
    counts = np.bincount(y, minlength=2).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_loss_fn(train_cfg: Dict, y_train: np.ndarray, device: torch.device) -> nn.Module:
    """Instantiate FocalLoss or class-weighted CrossEntropyLoss from config."""
    loss_type = str(train_cfg.get("loss_type", "focal")).lower()

    if loss_type == "focal":
        alpha_val = train_cfg.get("focal_alpha", None)
        if alpha_val is not None:
            a = float(alpha_val)
            alpha_tensor = torch.tensor([1.0 - a, a], dtype=torch.float32, device=device)
        else:
            alpha_tensor = compute_class_weights(y_train).to(device)
        gamma = float(train_cfg.get("focal_gamma", 2.0))
        return FocalLoss(alpha=alpha_tensor, gamma=gamma)

    if loss_type == "weighted_ce":
        weights = compute_class_weights(y_train).to(device)
        return nn.CrossEntropyLoss(weight=weights)

    raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected 'focal' or 'weighted_ce'.")