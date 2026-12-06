from typing import Any, Dict, Optional
import torch
import torch.nn as nn

from src.models.cnn_encoder import CNNEncoder
from src.models.fusion import GatedResidualFusion, RadiomicsEncoder
from src.models.gat_classifier import GATClassifier
from src.models.graph_builder import RadiomicsGuidedGraphBuilder


class PulmoGraphX(nn.Module):
    """
    Unified PulmoGraph-X architecture supporting clean ablation modes:
      - 'radiomics_only': Tabular radiomics MLP classifier
      - 'cnn_only':       Regularized CNN patch classifier
      - 'hybrid_gat':     CNN + Radiomics Gated Residual Fusion + Radiomics-Guided GATv2
    """

    VALID_MODES = ("radiomics_only", "cnn_only", "hybrid_gat")

    def __init__(self, cfg: Dict[str, Any], radiomics_dim: int, mode: Optional[str] = None):
        super().__init__()
        m_cfg = cfg["model"]
        g_cfg = cfg["graph"]
        gat_cfg = cfg["gat"]

        self.mode = (mode or m_cfg.get("mode", "hybrid_gat")).lower()
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode '{self.mode}'. Expected one of {self.VALID_MODES}.")

        self.radiomics_dim = int(radiomics_dim)
        dropout = float(m_cfg.get("dropout", 0.30))
        cnn_embed_dim = int(m_cfg.get("cnn_embed_dim", 128))
        rad_hidden_dim = int(m_cfg.get("radiomics_hidden_dim", 64))
        fusion_dim = int(m_cfg.get("fusion_dim", 128))

        self.cnn_encoder: Optional[CNNEncoder] = None
        self.rad_only_encoder: Optional[RadiomicsEncoder] = None
        self.fusion: Optional[GatedResidualFusion] = None
        self.graph_builder: Optional[RadiomicsGuidedGraphBuilder] = None
        self.gat: Optional[GATClassifier] = None
        self.head: Optional[nn.Module] = None

        if self.mode == "radiomics_only":
            self.rad_only_encoder = RadiomicsEncoder(
                in_dim=self.radiomics_dim,
                hidden_dim=rad_hidden_dim,
                dropout=dropout,
            )
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(rad_hidden_dim, 2),
            )

        elif self.mode == "cnn_only":
            self.cnn_encoder = CNNEncoder(
                backbone=str(m_cfg.get("cnn_backbone", "resnet18")),
                in_channels=int(m_cfg.get("in_channels", 3)),
                embed_dim=cnn_embed_dim,
                pretrained=bool(m_cfg.get("cnn_pretrained", False)),
                dropout=dropout,
            )
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(cnn_embed_dim, 2),
            )

        elif self.mode == "hybrid_gat":
            self.cnn_encoder = CNNEncoder(
                backbone=str(m_cfg.get("cnn_backbone", "resnet18")),
                in_channels=int(m_cfg.get("in_channels", 3)),
                embed_dim=cnn_embed_dim,
                pretrained=bool(m_cfg.get("cnn_pretrained", False)),
                dropout=dropout,
            )
            self.fusion = GatedResidualFusion(
                cnn_dim=cnn_embed_dim,
                radiomics_dim=self.radiomics_dim,
                radiomics_hidden_dim=rad_hidden_dim,
                fusion_dim=fusion_dim,
                dropout=dropout,
            )
            self.graph_builder = RadiomicsGuidedGraphBuilder(
                k_neighbors=int(g_cfg.get("k_neighbors", 6)),
                radiomics_weight=float(g_cfg.get("radiomics_weight", 0.65)),
                spatial_weight=float(g_cfg.get("spatial_weight", 0.35)),
                rbf_gamma=float(g_cfg.get("rbf_gamma", 0.1)),
                add_self_loops=bool(g_cfg.get("add_self_loops", True)),
            )
            self.gat = GATClassifier(
                in_dim=fusion_dim,
                hidden_dim=int(gat_cfg.get("hidden_dim", 64)),
                num_classes=2,
                num_heads=int(gat_cfg.get("num_heads", 4)),
                num_layers=int(gat_cfg.get("num_layers", 2)),
                layer_type=str(gat_cfg.get("layer_type", "gatv2")),
                dropout=float(gat_cfg.get("dropout", 0.30)),
                attention_dropout=float(gat_cfg.get("attention_dropout", 0.20)),
                edge_dim=1,
            )

    def get_gradcam_target_layer(self) -> nn.Module:
        if self.cnn_encoder is None:
            raise RuntimeError(f"Grad-CAM is not available in mode='{self.mode}' (no CNN encoder).")
        return self.cnn_encoder.get_target_layer()

    def enable_mc_dropout(self) -> None:
        """Keep BatchNorm/LayerNorm in eval mode while enabling Dropout layers for MC sampling."""
        self.eval()
        for module in self.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                module.train()

    def forward(
        self,
        patches: Optional[torch.Tensor],
        radiomics: Optional[torch.Tensor],
        coords: Optional[torch.Tensor] = None,
        return_details: bool = False,
    ) -> Dict[str, Any]:
        """
        Unified forward pass across all ablation modes.
        Returns a dictionary containing at minimum {'logits': Tensor(N, 2)}.
        When return_details=True in hybrid_gat mode, also returns graph, attention, and modality gate.
        """
        if self.mode == "radiomics_only":
            if radiomics is None:
                raise ValueError("radiomics tensor is required for mode='radiomics_only'.")
            h = self.rad_only_encoder(radiomics)
            logits = self.head(h)
            return {"logits": logits}

        if self.mode == "cnn_only":
            if patches is None:
                raise ValueError("patches tensor is required for mode='cnn_only'.")
            h = self.cnn_encoder(patches)
            logits = self.head(h)
            return {"logits": logits}

        # hybrid_gat mode
        if patches is None or radiomics is None:
            raise ValueError("Both patches and radiomics tensors are required for mode='hybrid_gat'.")

        cnn_emb = self.cnn_encoder(patches)
        fused_x, gate = self.fusion(cnn_emb, radiomics)

        # Combine anatomical coords (when available) with detached CNN embeddings for spatial/feature proximity
        if coords is not None:
            spatial_feat = torch.cat([coords.float(), cnn_emb.detach()], dim=-1)
        else:
            spatial_feat = cnn_emb.detach()

        graph = self.graph_builder.build(
            node_features=fused_x,
            radiomics_features=radiomics,
            spatial_features=spatial_feat,
        )

        logits, attn_weights = self.gat(
            graph.x,
            graph.edge_index,
            graph.edge_attr,
            return_attention_weights=return_details,
        )

        out: Dict[str, Any] = {"logits": logits}
        if return_details:
            out["graph"] = graph
            out["attention"] = attn_weights
            out["modality_gate"] = gate
            out["fused_embeddings"] = fused_x
        return out