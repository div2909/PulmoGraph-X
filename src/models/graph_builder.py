from typing import Optional
import torch
import torch.nn.functional as F
from torch_geometric.data import Data


class RadiomicsGuidedGraphBuilder:
    """
    Constructs PyG Data graphs over pulmonary nodule cohorts using hybrid edge weights:
        w_ij = alpha * Sim_radiomics(r_i, r_j) + (1 - alpha) * Prox_spatial_or_feature(s_i, s_j)
    Directed edges (j -> i) connect each node i to its top-k most similar neighbors j,
    plus optional self-loops (i -> i) with weight 1.0.
    """

    def __init__(
        self,
        k_neighbors: int = 6,
        radiomics_weight: float = 0.65,
        spatial_weight: float = 0.35,
        rbf_gamma: float = 0.1,
        add_self_loops: bool = True,
    ):
        total = radiomics_weight + spatial_weight
        self.k_neighbors = int(k_neighbors)
        self.radiomics_weight = float(radiomics_weight / max(total, 1e-8))
        self.spatial_weight = float(spatial_weight / max(total, 1e-8))
        self.rbf_gamma = float(rbf_gamma)
        self.add_self_loops = bool(add_self_loops)

    @torch.no_grad()
    def compute_affinity_matrix(
        self,
        radiomics_features: torch.Tensor,
        spatial_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute pairwise affinity matrix A in [0, 1] of shape (N, N)."""
        r = radiomics_features.detach().float()
        r_norm = F.normalize(r, p=2, dim=-1, eps=1e-8)
        # Cosine similarity shifted from [-1, 1] -> [0, 1]
        sim_rad = 0.5 * (torch.matmul(r_norm, r_norm.T).clamp(-1.0, 1.0) + 1.0)

        if spatial_features is not None and spatial_features.numel() > 0:
            s = spatial_features.detach().float()
            # Standardize spatial/feature vector scale so rbf_gamma behaves consistently
            s_std = s.std(dim=0, keepdim=True).clamp(min=1e-6)
            s_scaled = (s - s.mean(dim=0, keepdim=True)) / s_std
            dist_sq = torch.cdist(s_scaled, s_scaled, p=2).pow(2)
            # Normalize by feature dimension for scale-invariance
            dist_sq = dist_sq / max(float(s.shape[-1]), 1.0)
            sim_spa = torch.exp(-self.rbf_gamma * dist_sq)
            affinity = self.radiomics_weight * sim_rad + self.spatial_weight * sim_spa
        else:
            affinity = sim_rad

        return affinity.clamp(0.0, 1.0)

    def build(
        self,
        node_features: torch.Tensor,
        radiomics_features: torch.Tensor,
        spatial_features: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
    ) -> Data:
        """
        Build a PyG Data object containing:
            - x: (N, D) node features (keeps autograd graph intact)
            - edge_index: (2, E) source -> target index tensor
            - edge_attr: (E, 1) radiomics-guided edge weights in (0, 1]
        """
        n_nodes = node_features.shape[0]
        device = node_features.device

        affinity = self.compute_affinity_matrix(radiomics_features, spatial_features)

        src_list = []
        dst_list = []
        weight_list = []

        # Select top-k neighbors (excluding self) for each target node i
        k = min(self.k_neighbors, max(0, n_nodes - 1))
        if k > 0:
            masked_aff = affinity.clone()
            masked_aff.fill_diagonal_(-1.0)
            topk_vals, topk_idx = torch.topk(masked_aff, k=k, dim=1)

            # Edge direction: neighbor j -> target node i
            dst_nodes = torch.arange(n_nodes, device=device).unsqueeze(1).expand(-1, k).reshape(-1)
            src_nodes = topk_idx.reshape(-1)
            edge_weights = topk_vals.reshape(-1).clamp(min=1e-4, max=1.0)

            src_list.append(src_nodes)
            dst_list.append(dst_nodes)
            weight_list.append(edge_weights)

        if self.add_self_loops or k == 0:
            self_idx = torch.arange(n_nodes, device=device)
            src_list.append(self_idx)
            dst_list.append(self_idx)
            weight_list.append(torch.ones(n_nodes, device=device, dtype=torch.float32))

        edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0).long()
        edge_attr = torch.cat(weight_list).unsqueeze(-1).float()

        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
        )
        if y is not None:
            data.y = y
        return data