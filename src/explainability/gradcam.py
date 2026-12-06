from pathlib import Path
from typing import Literal, Optional, Tuple
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


class NoduleGradCAM:
    """Grad-CAM and Grad-CAM++ generator for PulmoGraph-X CNN backbones."""

    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None):
        self.model = model
        self.target_layer = target_layer or model.get_gradcam_target_layer()

    def generate(
        self,
        patches: torch.Tensor,
        radiomics: Optional[torch.Tensor],
        coords: Optional[torch.Tensor],
        target_idx: int = 0,
        target_class: int = 1,
        method: Literal["gradcam", "gradcam++"] = "gradcam++",
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """
        Compute normalized 2D Grad-CAM / Grad-CAM++ heatmap in [0, 1] for nodule `target_idx`.
        Returns shape (H, W) matching the input CT patch resolution.
        """
        device = device or next(self.model.parameters()).device
        activations_store = []
        gradients_store = []

        def fwd_hook(_module, _inp, output):
            activations_store.append(output.detach())

        def bwd_hook(_module, _grad_in, grad_out):
            gradients_store.append(grad_out[0].detach())

        h_fwd = self.target_layer.register_forward_hook(fwd_hook)
        h_bwd = self.target_layer.register_full_backward_hook(bwd_hook)

        try:
            self.model.eval()
            self.model.zero_grad(set_to_none=True)

            p_in = patches.to(device).clone().detach().requires_grad_(True)
            r_in = radiomics.to(device) if radiomics is not None else None
            c_in = coords.to(device) if coords is not None else None

            with torch.enable_grad():
                out = self.model(p_in, r_in, c_in, return_details=False)
                score = out["logits"][target_idx, target_class]
                score.backward()

            act = activations_store[0][target_idx]      # (C, h, w)
            grad = gradients_store[0][target_idx]       # (C, h, w)

            if method == "gradcam++":
                grad_sq = grad.pow(2)
                grad_cube = grad.pow(3)
                sum_act_grad_cube = (act * grad_cube).sum(dim=(1, 2), keepdim=True)
                alpha_denom = 2.0 * grad_sq + sum_act_grad_cube + 1e-7
                alpha = grad_sq / alpha_denom
                weights = (alpha * F.relu(grad)).sum(dim=(1, 2))
            else:
                weights = grad.mean(dim=(1, 2))

            cam = torch.sum(weights[:, None, None] * act, dim=0)
            cam = F.relu(cam).cpu().numpy()

            if cam.max() > 1e-8:
                cam = (cam - cam.min()) / (cam.max() - cam.min())
            else:
                cam = np.zeros_like(cam)

            target_h, target_w = patches.shape[-2], patches.shape[-1]
            cam_resized = cv2.resize(cam.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            cam_resized = np.clip(cam_resized, 0.0, 1.0)
            return cam_resized
        finally:
            h_fwd.remove()
            h_bwd.remove()


def overlay_heatmap_on_ct(
    ct_slice: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] saliency heatmap onto a grayscale [0, 1] CT slice -> RGB uint8."""
    ct_norm = np.clip(ct_slice.astype(np.float32), 0.0, 1.0)
    ct_rgb = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)

    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0.0, 1.0)), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    blended = (1.0 - alpha) * ct_rgb + alpha * heatmap_rgb
    return np.uint8(np.clip(blended * 255.0, 0, 255))


def save_gradcam_figure(
    patch: np.ndarray,
    mask: np.ndarray,
    cam: np.ndarray,
    output_path: Path,
    title: str = "Grad-CAM++ Visual Saliency",
) -> None:
    """Save 3-panel visual explanation: CT + ROI contour, Saliency map, and Overlay."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ct_slice = patch[patch.shape[0] // 2] if patch.ndim == 3 else patch
    overlay = overlay_heatmap_on_ct(ct_slice, cam, alpha=0.45)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(ct_slice, cmap="gray", vmin=0.0, vmax=1.0)
    if mask is not None and mask.sum() > 0:
        axes[0].contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
    axes[0].set_title("CT Patch + ROI Contour")
    axes[0].axis("off")

    im = axes[1].imshow(cam, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title("Grad-CAM++ Saliency")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    if mask is not None and mask.sum() > 0:
        axes[2].contour(mask, levels=[0.5], colors="white", linewidths=1.0, linestyles="--")
    axes[2].set_title("Blended Overlay")
    axes[2].axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)