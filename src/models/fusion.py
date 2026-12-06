from typing import Tuple
import torch
import torch.nn as nn


class RadiomicsEncoder(nn.Module):
    """Regularized tabular MLP encoder for selected & scaled radiomics features."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.skip = nn.Linear(in_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.net(x) + self.skip(x))


class GatedResidualFusion(nn.Module):
    """
    Gated + Residual Multi-Modal Fusion Module.
    Computes an element-wise modality gate g in (0, 1) between visual and radiomics
    projections, then adds an explicit radiomics residual skip so quantitative ROI
    cues are never washed out by deep visual embeddings.
    """

    def __init__(
        self,
        cnn_dim: int,
        radiomics_dim: int,
        radiomics_hidden_dim: int = 64,
        fusion_dim: int = 128,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.rad_encoder = RadiomicsEncoder(
            in_dim=radiomics_dim,
            hidden_dim=radiomics_hidden_dim,
            dropout=dropout,
        )
        self.vis_proj = nn.Sequential(
            nn.Linear(cnn_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        self.rad_proj = nn.Sequential(
            nn.Linear(radiomics_hidden_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        # Learnable modality gate: closer to 1 favors visual, closer to 0 favors radiomics
        self.gate_net = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(fusion_dim)

    def forward(
        self,
        cnn_emb: torch.Tensor,
        radiomics_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            fused: (N, fusion_dim) fused node representations
            gate:  (N, fusion_dim) modality gate values in (0, 1) for inspection
        """
        rad_hidden = self.rad_encoder(radiomics_feat)
        h_vis = self.vis_proj(cnn_emb)
        h_rad = self.rad_proj(rad_hidden)

        gate = self.gate_net(torch.cat([h_vis, h_rad], dim=-1))
        gated = gate * h_vis + (1.0 - gate) * h_rad

        # Residual skip explicitly anchors tabular radiomics cues
        fused = self.out_norm(self.refine(gated) + h_rad + 0.5 * h_vis)
        return fused, gate