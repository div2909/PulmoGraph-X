import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GATv2Conv

from src.models.fusion import RadiomicsEncoder


class BasicBlock3D(nn.Module):
    """3D Residual block with spatial/volumetric stride support."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Tuple[int, int, int] = (1, 1, 1),
    ):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(out_channels)

        if stride != (1, 1, 1) or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x), inplace=True)
        return out


class ResNet3DEncoder(nn.Module):
    """
    Compact 3D ResNet encoder operating on (B, 1, D, H, W) CT stacks.
    Uses spatial downsampling (1, 2, 2) so both 2.5D (D=3) and full 3D volumes work cleanly.
    """

    def __init__(self, embed_dim: int = 128, dropout: float = 0.30):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = BasicBlock3D(32, 32, stride=(1, 1, 1))
        self.layer2 = BasicBlock3D(32, 64, stride=(1, 2, 2))
        self.layer3 = BasicBlock3D(64, 128, stride=(1, 2, 2))
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.proj = nn.Sequential(
            nn.Linear(128, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.feat_channels = 128

    def forward_features(self, patches: torch.Tensor) -> torch.Tensor:
        # patches: (B, D, H, W) -> (B, 1, D, H, W)
        x = patches.unsqueeze(1) if patches.ndim == 4 else patches
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(patches)
        pooled = self.pool(feat).flatten(1)
        return self.proj(pooled)


class ResNet3DClassifier(nn.Module):
    """Baseline 4: Pure 3D ResNet deep-learning baseline."""

    def __init__(self, embed_dim: int = 128, dropout: float = 0.30):
        super().__init__()
        self.encoder = ResNet3DEncoder(embed_dim=embed_dim, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 2))

    def forward(self, patches: torch.Tensor, radiomics: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.head(self.encoder(patches))


class CNN3DRadiomicsFusion(nn.Module):
    """Baseline 5: 3D CNN + Radiomics concatenation feature-fusion baseline (no graph)."""

    def __init__(
        self,
        radiomics_dim: int,
        cnn_dim: int = 128,
        rad_dim: int = 64,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.cnn = ResNet3DEncoder(embed_dim=cnn_dim, dropout=dropout)
        self.rad = RadiomicsEncoder(in_dim=radiomics_dim, hidden_dim=rad_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(cnn_dim + rad_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 2),
        )

    def forward(self, patches: torch.Tensor, radiomics: torch.Tensor) -> torch.Tensor:
        h_cnn = self.cnn(patches)
        h_rad = self.rad(radiomics)
        return self.head(torch.cat([h_cnn, h_rad], dim=-1))


@torch.no_grad()
def _build_radiomics_knn_edges(
    radiomics: torch.Tensor,
    k_neighbors: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build kNN graph in standardized radiomics space with 4D edge attributes:
    [cosine_similarity, normalized_l2_dist, mean_l1_dist, abs_mean_diff].
    """
    n_nodes, rad_dim = radiomics.shape
    device = radiomics.device
    r = radiomics.detach().float()
    r_norm = F.normalize(r, p=2, dim=-1, eps=1e-8)
    sim = torch.matmul(r_norm, r_norm.T)

    src_list, dst_list = [], []
    k = min(k_neighbors, max(0, n_nodes - 1))
    if k > 0:
        sim_masked = sim.clone()
        sim_masked.fill_diagonal_(-2.0)
        _, topk_idx = torch.topk(sim_masked, k=k, dim=1)
        dst_nodes = torch.arange(n_nodes, device=device).unsqueeze(1).expand(-1, k).reshape(-1)
        src_nodes = topk_idx.reshape(-1)
        src_list.append(src_nodes)
        dst_list.append(dst_nodes)

    self_idx = torch.arange(n_nodes, device=device)
    src_list.append(self_idx)
    dst_list.append(self_idx)

    edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0).long()

    r_dst = r[edge_index[1]]
    r_src = r[edge_index[0]]
    diff = r_dst - r_src

    cos_sim = F.cosine_similarity(r_dst, r_src, dim=-1, eps=1e-8)
    l2_dist = torch.norm(diff, p=2, dim=-1) / math.sqrt(max(rad_dim, 1))
    l1_dist = torch.mean(torch.abs(diff), dim=-1)
    mean_diff = torch.abs(r_dst.mean(dim=-1) - r_src.mean(dim=-1))

    edge_attr = torch.stack([cos_sim, l2_dist, l1_dist, mean_diff], dim=-1).float()
    return edge_index, edge_attr


class RadiomicsGATBaseline(nn.Module):
    """Baseline 6: Pure GAT graph-learning baseline over radiomics kNN graph (no CNN fusion)."""

    def __init__(
        self,
        radiomics_dim: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        k_neighbors: int = 6,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.k_neighbors = k_neighbors
        self.dropout = dropout
        self.in_proj = RadiomicsEncoder(in_dim=radiomics_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.gat1 = GATConv(
            hidden_dim, hidden_dim, heads=num_heads, concat=True, dropout=dropout, add_self_loops=False
        )
        self.norm1 = nn.LayerNorm(hidden_dim * num_heads)
        self.gat2 = GATConv(
            hidden_dim * num_heads, hidden_dim, heads=num_heads, concat=False, dropout=dropout, add_self_loops=False
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 2))

    def forward(self, patches: Optional[torch.Tensor], radiomics: torch.Tensor) -> torch.Tensor:
        edge_index, _ = _build_radiomics_knn_edges(radiomics, k_neighbors=self.k_neighbors)
        h = self.in_proj(radiomics)
        h = F.elu(self.norm1(self.gat1(h, edge_index)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.elu(self.norm2(self.gat2(h, edge_index)))
        return self.head(h)


class RGGANetBaseline(nn.Module):
    """
    Baseline 7: RGGA-Net-inspired comparison model.
    Combines:
      1. Parallel 3D CNN + Radiomics tokenizers
      2. Multi-head Cross-Modal Attention (8 spatial image tokens querying F radiomics tokens)
      3. Radiomics kNN graph with 4D inter-nodule difference edge attributes
      4. Learned Radiomics Edge Gate MLP modulating edge features before 2 stacked residual GATv2 layers
    """

    def __init__(
        self,
        radiomics_dim: int,
        d_model: int = 128,
        hidden_dim: int = 64,
        num_heads: int = 4,
        k_neighbors: int = 6,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.radiomics_dim = radiomics_dim
        self.k_neighbors = k_neighbors
        self.dropout = dropout

        self.cnn = ResNet3DEncoder(embed_dim=d_model, dropout=dropout)
        self.img_token_proj = nn.Linear(self.cnn.feat_channels, d_model)

        # Map each scalar radiomics feature into its own d_model token
        self.rad_token_weight = nn.Parameter(torch.randn(1, radiomics_dim, d_model) * 0.05)
        self.rad_token_bias = nn.Parameter(torch.zeros(1, radiomics_dim, d_model))

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.fuse_norm = nn.LayerNorm(d_model)

        # Learned radiomics edge gate MLP taking [r_i, r_j, r_i - r_j]
        self.edge_gate = nn.Sequential(
            nn.Linear(radiomics_dim * 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 4),
            nn.Sigmoid(),
        )

        self.conv1 = GATv2Conv(
            d_model, hidden_dim, heads=num_heads, concat=True, edge_dim=4, dropout=dropout, add_self_loops=False
        )
        self.res1 = nn.Linear(d_model, hidden_dim * num_heads)
        self.norm1 = nn.LayerNorm(hidden_dim * num_heads)

        self.conv2 = GATv2Conv(
            hidden_dim * num_heads, hidden_dim, heads=num_heads, concat=False, edge_dim=4, dropout=dropout, add_self_loops=False
        )
        self.res2 = nn.Linear(hidden_dim * num_heads, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, patches: torch.Tensor, radiomics: torch.Tensor) -> torch.Tensor:
        # 1. Image tokens (8 spatial tokens from 3D CNN feature map)
        feat_map = self.cnn.forward_features(patches)                                # (N, 128, D, H', W')
        img_tokens = F.adaptive_avg_pool3d(feat_map, (1, 2, 4)).flatten(2).transpose(1, 2)  # (N, 8, 128)
        img_tokens = self.img_token_proj(img_tokens)                                 # (N, 8, d_model)

        # 2. Radiomics tokens (F tokens, one per selected radiomics feature)
        rad_tokens = radiomics.unsqueeze(-1) * self.rad_token_weight + self.rad_token_bias  # (N, F, d_model)

        # 3. Cross-modal attention fusion
        attn_out, _ = self.cross_attn(query=img_tokens, key=rad_tokens, value=rad_tokens)
        h = self.fuse_norm(attn_out.mean(dim=1) + img_tokens.mean(dim=1))

        # 4. Radiomics-guided gated graph attention
        edge_index, edge_attr = _build_radiomics_knn_edges(radiomics, k_neighbors=self.k_neighbors)
        r_i = radiomics[edge_index[1]]
        r_j = radiomics[edge_index[0]]
        gate = self.edge_gate(torch.cat([r_i, r_j, r_i - r_j], dim=-1))
        gated_edge_attr = edge_attr * gate

        h1 = F.elu(self.norm1(self.conv1(h, edge_index, edge_attr=gated_edge_attr) + self.res1(h)))
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h2 = F.elu(self.norm2(self.conv2(h1, edge_index, edge_attr=gated_edge_attr) + self.res2(h1)))
        return self.head(h2)