from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cnn_encoder import CNNEncoder
from src.models.fusion import GatedResidualFusion, RadiomicsEncoder
from src.models.gat_classifier import GATClassifier
from src.models.graph_builder import RadiomicsGuidedGraphBuilder


class MonotonicOrdinalHead(nn.Module):
    """
    Cumulative-link ordinal head for 5-level malignancy grading (LIDC ratings 1..5).
    Guarantees monotonic cumulative logits z_1 >= z_2 >= z_3 >= z_4 by construction
    via positive Softplus decrements, yielding valid 5-class probabilities.
    """

    def __init__(self, in_dim: int, dropout: float = 0.30, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, num_classes - 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(x)  # (N, 4)
        z0 = raw[:, 0]
        z1 = z0 - F.softplus(raw[:, 1])
        z2 = z1 - F.softplus(raw[:, 2])
        z3 = z2 - F.softplus(raw[:, 3])
        cum_logits = torch.stack([z0, z1, z2, z3], dim=-1)  # P(y >= 2..5)
        cum_probs = torch.sigmoid(cum_logits)

        p1 = 1.0 - cum_probs[:, 0]
        p2 = cum_probs[:, 0] - cum_probs[:, 1]
        p3 = cum_probs[:, 1] - cum_probs[:, 2]
        p4 = cum_probs[:, 2] - cum_probs[:, 3]
        p5 = cum_probs[:, 3]
        probs = torch.stack([p1, p2, p3, p4, p5], dim=-1).clamp(min=1e-7, max=1.0)
        probs = probs / probs.sum(dim=-1, keepdim=True)

        grades = torch.arange(1, 6, device=x.device, dtype=probs.dtype)
        expected_rating = (probs * grades).sum(dim=-1)
        return cum_logits, probs, expected_rating


def coral_ordinal_loss(cum_logits: torch.Tensor, ordinal_targets: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy over cumulative thresholds y >= 1, 2, 3, 4 (for 0-indexed classes 0..4)."""
    thresholds = torch.arange(1, cum_logits.shape[-1] + 1, device=cum_logits.device).unsqueeze(0)
    targets = (ordinal_targets.long().unsqueeze(1) >= thresholds).float()
    return F.binary_cross_entropy_with_logits(cum_logits, targets)


class PulmoGraphX(nn.Module):
    """
    Unified PulmoGraph-X architecture supporting 5 controlled ablation modes:
    - 'radiomics_only': Tabular radiomics MLP classifier
    - 'cnn_only':       Regularized ResNet-18 patch classifier
    - 'cnn_radiomics':  ResNet-18 + PyRadiomics Gated Residual Fusion (no graph)
    - 'cnn_gat':        ResNet-18 + Visual-kNN GATv2 (no radiomics)
    - 'hybrid_gat':     Complete PulmoGraph-X (Gated Fusion + Multi-Relational Disagreement-Aware Inductive GATv2)
    Includes both primary binary malignancy logits and auxiliary monotonic 1-5 ordinal predictions.
    """

    VALID_MODES = ("radiomics_only", "cnn_only", "cnn_radiomics", "cnn_gat", "hybrid_gat")

    def __init__(self, cfg: Dict[str, Any], radiomics_dim: int, mode: Optional[str] = None):
        super().__init__()
        m_cfg = cfg["model"]
        g_cfg = cfg["graph"]
        gat_cfg = cfg["gat"]

        self.mode = (mode or m_cfg.get("mode", "hybrid_gat")).lower()
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode '{self.mode}'. Expected one of {self.VALID_MODES}.")

        self.radiomics_dim = int(radiomics_dim)
        self.modality_dropout = float(m_cfg.get("modality_dropout", 0.15))
        dropout = float(m_cfg.get("dropout", 0.30))
        cnn_embed_dim = int(m_cfg.get("cnn_embed_dim", 128))
        rad_hidden_dim = int(m_cfg.get("radiomics_hidden_dim", 64))
        fusion_dim = int(m_cfg.get("fusion_dim", 128))
        freeze_early = bool(m_cfg.get("freeze_early_layers", False))

        self.cnn_encoder: Optional[CNNEncoder] = None
        self.rad_only_encoder: Optional[RadiomicsEncoder] = None
        self.fusion: Optional[GatedResidualFusion] = None
        self.graph_builder: Optional[RadiomicsGuidedGraphBuilder] = None
        self.gat: Optional[GATClassifier] = None
        self.head: Optional[nn.Module] = None
        self.fused_skip_head: Optional[nn.Module] = None
        self.gat_blend_logit: Optional[nn.Parameter] = None
        self.ordinal_head: Optional[MonotonicOrdinalHead] = None

        self._ref_bank: Optional[Dict[str, torch.Tensor]] = None

        if self.mode == "radiomics_only":
            self.rad_only_encoder = RadiomicsEncoder(
                in_dim=self.radiomics_dim, hidden_dim=rad_hidden_dim, dropout=dropout
            )
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(rad_hidden_dim, 2))
            self.ordinal_head = MonotonicOrdinalHead(rad_hidden_dim, dropout=dropout)

        elif self.mode == "cnn_only":
            self.cnn_encoder = CNNEncoder(
                backbone=str(m_cfg.get("cnn_backbone", "resnet18")),
                in_channels=int(m_cfg.get("in_channels", 3)),
                embed_dim=cnn_embed_dim,
                pretrained=bool(m_cfg.get("cnn_pretrained", False)),
                dropout=dropout,
                freeze_early_layers=freeze_early,
            )
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cnn_embed_dim, 2))
            self.ordinal_head = MonotonicOrdinalHead(cnn_embed_dim, dropout=dropout)

        elif self.mode == "cnn_radiomics":
            self.cnn_encoder = CNNEncoder(
                backbone=str(m_cfg.get("cnn_backbone", "resnet18")),
                in_channels=int(m_cfg.get("in_channels", 3)),
                embed_dim=cnn_embed_dim,
                pretrained=bool(m_cfg.get("cnn_pretrained", False)),
                dropout=dropout,
                freeze_early_layers=freeze_early,
            )
            self.fusion = GatedResidualFusion(
                cnn_dim=cnn_embed_dim,
                radiomics_dim=self.radiomics_dim,
                radiomics_hidden_dim=rad_hidden_dim,
                fusion_dim=fusion_dim,
                dropout=dropout,
            )
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(fusion_dim, 2))
            self.ordinal_head = MonotonicOrdinalHead(fusion_dim, dropout=dropout)

        elif self.mode == "cnn_gat":
            self.cnn_encoder = CNNEncoder(
                backbone=str(m_cfg.get("cnn_backbone", "resnet18")),
                in_channels=int(m_cfg.get("in_channels", 3)),
                embed_dim=cnn_embed_dim,
                pretrained=bool(m_cfg.get("cnn_pretrained", False)),
                dropout=dropout,
                freeze_early_layers=freeze_early,
            )
            self.graph_builder = RadiomicsGuidedGraphBuilder(
                k_neighbors=int(g_cfg.get("k_neighbors", 4)),
                radiomics_weight=1.0,
                spatial_weight=0.0,
                rbf_gamma=float(g_cfg.get("rbf_gamma", 0.1)),
                add_self_loops=bool(g_cfg.get("add_self_loops", True)),
                multi_relational=False,
            )
            self.gat = GATClassifier(
                in_dim=cnn_embed_dim,
                hidden_dim=int(gat_cfg.get("hidden_dim", 64)),
                num_classes=2,
                num_heads=int(gat_cfg.get("num_heads", 4)),
                num_layers=int(gat_cfg.get("num_layers", 1)),
                layer_type=str(gat_cfg.get("layer_type", "gatv2")),
                dropout=float(gat_cfg.get("dropout", 0.35)),
                attention_dropout=float(gat_cfg.get("attention_dropout", 0.25)),
                edge_dim=1,
            )
            self.fused_skip_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cnn_embed_dim, 2))
            self.gat_blend_logit = nn.Parameter(torch.tensor(0.0))
            self.ordinal_head = MonotonicOrdinalHead(cnn_embed_dim, dropout=dropout)

        elif self.mode == "hybrid_gat":
            self.cnn_encoder = CNNEncoder(
                backbone=str(m_cfg.get("cnn_backbone", "resnet18")),
                in_channels=int(m_cfg.get("in_channels", 3)),
                embed_dim=cnn_embed_dim,
                pretrained=bool(m_cfg.get("cnn_pretrained", False)),
                dropout=dropout,
                freeze_early_layers=freeze_early,
            )
            self.fusion = GatedResidualFusion(
                cnn_dim=cnn_embed_dim,
                radiomics_dim=self.radiomics_dim,
                radiomics_hidden_dim=rad_hidden_dim,
                fusion_dim=fusion_dim,
                dropout=dropout,
            )
            self.graph_builder = RadiomicsGuidedGraphBuilder(
                k_neighbors=int(g_cfg.get("k_neighbors", 4)),
                radiomics_weight=float(g_cfg.get("radiomics_weight", 0.70)),
                spatial_weight=float(g_cfg.get("spatial_weight", 0.30)),
                rbf_gamma=float(g_cfg.get("rbf_gamma", 0.1)),
                add_self_loops=bool(g_cfg.get("add_self_loops", True)),
                multi_relational=True,
            )
            self.gat = GATClassifier(
                in_dim=fusion_dim,
                hidden_dim=int(gat_cfg.get("hidden_dim", 64)),
                num_classes=2,
                num_heads=int(gat_cfg.get("num_heads", 4)),
                num_layers=int(gat_cfg.get("num_layers", 1)),
                layer_type=str(gat_cfg.get("layer_type", "gatv2")),
                dropout=float(gat_cfg.get("dropout", 0.35)),
                attention_dropout=float(gat_cfg.get("attention_dropout", 0.25)),
                edge_dim=3,
            )
            self.fused_skip_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(fusion_dim, 2))
            self.gat_blend_logit = nn.Parameter(torch.tensor(0.0))
            self.ordinal_head = MonotonicOrdinalHead(fusion_dim, dropout=dropout)

    @property
    def has_reference_bank(self) -> bool:
        return self._ref_bank is not None

    def set_reference_bank(self, bank: Optional[Dict[str, torch.Tensor]]) -> None:
        if bank is None:
            self._ref_bank = None
            return
        self._ref_bank = {k: v.detach().cpu() for k, v in bank.items() if v is not None}

    def clear_reference_bank(self) -> None:
        self._ref_bank = None

    @torch.no_grad()
    def fit_reference_bank(
        self,
        train_patches: torch.Tensor,
        train_radiomics: Optional[torch.Tensor],
        device: torch.device,
        batch_size: int = 64,
        train_agreement: Optional[torch.Tensor] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Precompute frozen training-cohort embeddings & annotator agreement weights for inductive GAT."""
        if self.mode not in ("hybrid_gat", "cnn_gat"):
            self._ref_bank = None
            return None

        was_training = self.training
        self.eval()

        cnn_chunks = []
        n = train_patches.shape[0]
        for start in range(0, n, batch_size):
            bp = train_patches[start : start + batch_size].to(device)
            cnn_chunks.append(self.cnn_encoder(bp).detach())
        cnn_emb = torch.cat(cnn_chunks, dim=0)

        agree_cpu = (
            train_agreement.detach().float().cpu()
            if train_agreement is not None
            else torch.ones(n, dtype=torch.float32)
        )

        if self.mode == "hybrid_gat":
            rad_d = train_radiomics.to(device)
            fused_x, _ = self.fusion(cnn_emb, rad_d)
            bank = {
                "node_features": fused_x.detach().cpu(),
                "radiomics": rad_d.detach().cpu(),
                "visual": cnn_emb.detach().cpu(),
                "agreement": agree_cpu,
            }
        else:
            bank = {
                "node_features": cnn_emb.detach().cpu(),
                "radiomics": cnn_emb.detach().cpu(),
                "visual": cnn_emb.detach().cpu(),
                "agreement": agree_cpu,
            }

        self._ref_bank = bank
        if was_training:
            self.train()
        return bank

    def _encode_cnn(self, patches: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
        if self.training or patches.shape[0] <= chunk_size:
            return self.cnn_encoder(patches)
        chunks = [
            self.cnn_encoder(patches[i : i + chunk_size])
            for i in range(0, patches.shape[0], chunk_size)
        ]
        return torch.cat(chunks, dim=0)

    def _apply_modality_dropout(
        self, cnn_emb: torch.Tensor, radiomics: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mutually exclusive modality dropout during training to encourage adaptive gating."""
        if (not self.training) or self.modality_dropout <= 0.0:
            return cnn_emb, radiomics
        p = min(self.modality_dropout, 0.45)
        u = torch.rand(cnn_emb.size(0), 1, device=cnn_emb.device)
        rad_keep = (u >= p).to(radiomics.dtype)
        vis_keep = ((u < p) | (u >= 2.0 * p)).to(cnn_emb.dtype)
        return cnn_emb * vis_keep, radiomics * rad_keep

    def get_gradcam_target_layer(self) -> nn.Module:
        if self.cnn_encoder is None:
            raise RuntimeError(f"Grad-CAM is not available in mode='{self.mode}' (no CNN encoder).")
        return self.cnn_encoder.get_target_layer()

    def enable_mc_dropout(self) -> None:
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
        use_reference_bank: bool = True,
        node_agreement: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if self.mode == "radiomics_only":
            if radiomics is None:
                raise ValueError("radiomics tensor is required for mode='radiomics_only'.")
            rep = self.rad_only_encoder(radiomics)
            ord_cum, ord_probs, exp_rating = self.ordinal_head(rep)
            return {
                "logits": self.head(rep),
                "ordinal_cum_logits": ord_cum,
                "ordinal_probs": ord_probs,
                "expected_rating": exp_rating,
            }

        if self.mode == "cnn_only":
            if patches is None:
                raise ValueError("patches tensor is required for mode='cnn_only'.")
            rep = self._encode_cnn(patches)
            ord_cum, ord_probs, exp_rating = self.ordinal_head(rep)
            return {
                "logits": self.head(rep),
                "ordinal_cum_logits": ord_cum,
                "ordinal_probs": ord_probs,
                "expected_rating": exp_rating,
            }

        if self.mode == "cnn_radiomics":
            if patches is None or radiomics is None:
                raise ValueError("Both patches and radiomics are required for mode='cnn_radiomics'.")
            cnn_emb = self._encode_cnn(patches)
            cnn_in, rad_in = self._apply_modality_dropout(cnn_emb, radiomics)
            fused_x, gate = self.fusion(cnn_in, rad_in)
            ord_cum, ord_probs, exp_rating = self.ordinal_head(fused_x)
            out: Dict[str, Any] = {
                "logits": self.head(fused_x),
                "ordinal_cum_logits": ord_cum,
                "ordinal_probs": ord_probs,
                "expected_rating": exp_rating,
            }
            if return_details:
                out["modality_gate"] = gate
                out["fused_embeddings"] = fused_x
            return out

        # Graph modes: 'cnn_gat' or 'hybrid_gat'
        if patches is None:
            raise ValueError(f"patches tensor is required for mode='{self.mode}'.")

        cnn_emb = self._encode_cnn(patches)
        gate = None
        if self.mode == "hybrid_gat":
            if radiomics is None:
                raise ValueError("radiomics tensor is required for mode='hybrid_gat'.")
            cnn_in, rad_in = self._apply_modality_dropout(cnn_emb, radiomics)
            node_x, gate = self.fusion(cnn_in, rad_in)
            edge_primary = radiomics
            edge_aux = cnn_emb.detach()
        else:
            node_x = cnn_emb
            edge_primary = cnn_emb.detach()
            edge_aux = None

        n_query = node_x.shape[0]
        inductive_active = bool(use_reference_bank and (self._ref_bank is not None) and (not self.training))

        if inductive_active:
            graph = self.graph_builder.build_inductive(
                query_node_features=node_x,
                query_radiomics=edge_primary,
                ref_node_features=self._ref_bank["node_features"],
                ref_radiomics=self._ref_bank["radiomics"],
                query_visual=edge_aux,
                ref_visual=self._ref_bank.get("visual") if edge_aux is not None else None,
                ref_agreement=self._ref_bank.get("agreement"),
            )
        else:
            graph = self.graph_builder.build(
                node_features=node_x,
                radiomics_features=edge_primary,
                spatial_features=edge_aux,
                node_agreement=node_agreement if self.training else None,
            )

        gat_logits_all, attn_weights = self.gat(
            graph.x,
            graph.edge_index,
            graph.edge_attr,
            return_attention_weights=return_details,
        )
        gat_logits = gat_logits_all[:n_query]
        node_logits = self.fused_skip_head(node_x)
        alpha_gat = torch.sigmoid(self.gat_blend_logit)
        logits = alpha_gat * gat_logits + (1.0 - alpha_gat) * node_logits

        ord_cum, ord_probs, exp_rating = self.ordinal_head(node_x)

        out = {
            "logits": logits,
            "ordinal_cum_logits": ord_cum,
            "ordinal_probs": ord_probs,
            "expected_rating": exp_rating,
        }
        if return_details:
            out["graph"] = graph
            out["attention"] = attn_weights
            out["fused_embeddings"] = node_x
            out["gat_blend_weight"] = float(alpha_gat.detach().item())
            out["using_reference_bank"] = inductive_active
            out["num_query_nodes"] = n_query
            if gate is not None:
                out["modality_gate"] = gate
        return out