from typing import Optional
import torch
import torch.nn.functional as F
from torch_geometric.data import Data


class RadiomicsGuidedGraphBuilder:
    """
    Constructs PyG Data graphs over pulmonary nodule cohorts:
      - Standard mode (`multi_relational=False`, edge_dim=1): blended affinity w_ij.
      - Multi-relational disagreement-aware mode (`multi_relational=True`, edge_dim=3):
        edge_attr = [sim_radiomics(i, j), sim_visual(i, j), source_agreement(j)],
        where source_agreement(j) = 1 / (1 + annotator_std_j) is taken strictly from
        training reference nodes (zero test label leakage).
    """

    def __init__(
        self,
        k_neighbors: int = 6,
        radiomics_weight: float = 0.65,
        spatial_weight: float = 0.35,
        rbf_gamma: float = 0.1,
        add_self_loops: bool = True,
        multi_relational: bool = False,
    ):
        total = radiomics_weight + spatial_weight
        self.k_neighbors = int(k_neighbors)
        self.radiomics_weight = float(radiomics_weight / max(total, 1e-8))
        self.spatial_weight = float(spatial_weight / max(total, 1e-8))
        self.rbf_gamma = float(rbf_gamma)
        self.add_self_loops = bool(add_self_loops)
        self.multi_relational = bool(multi_relational)

    @torch.no_grad()
    def compute_relation_matrices(
        self,
        rad_a: torch.Tensor,
        rad_b: torch.Tensor,
        aux_a: Optional[torch.Tensor] = None,
        aux_b: Optional[torch.Tensor] = None,
    ):
        """Return (blended_affinity, sim_rad, sim_vis) each in [0, 1] of shape (N_a, N_b)."""
        ra = F.normalize(rad_a.detach().float(), p=2, dim=-1, eps=1e-8)
        rb = F.normalize(rad_b.detach().float(), p=2, dim=-1, eps=1e-8)
        sim_rad = 0.5 * (torch.matmul(ra, rb.T).clamp(-1.0, 1.0) + 1.0)

        if (
            aux_a is not None
            and aux_b is not None
            and aux_a.numel() > 0
            and aux_b.numel() > 0
        ):
            sa = F.normalize(aux_a.detach().float(), p=2, dim=-1, eps=1e-8)
            sb = F.normalize(aux_b.detach().float(), p=2, dim=-1, eps=1e-8)
            sim_vis = 0.5 * (torch.matmul(sa, sb.T).clamp(-1.0, 1.0) + 1.0)
            affinity = self.radiomics_weight * sim_rad + self.spatial_weight * sim_vis
        else:
            sim_vis = sim_rad
            affinity = sim_rad

        return affinity.clamp(0.0, 1.0), sim_rad.clamp(0.0, 1.0), sim_vis.clamp(0.0, 1.0)

    @torch.no_grad()
    def compute_cross_affinity(
        self,
        rad_a: torch.Tensor,
        rad_b: torch.Tensor,
        aux_a: Optional[torch.Tensor] = None,
        aux_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        affinity, _, _ = self.compute_relation_matrices(rad_a, rad_b, aux_a, aux_b)
        return affinity

    @torch.no_grad()
    def compute_affinity_matrix(
        self,
        radiomics_features: torch.Tensor,
        spatial_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.compute_cross_affinity(
            radiomics_features, radiomics_features, spatial_features, spatial_features
        )

    def build(
        self,
        node_features: torch.Tensor,
        radiomics_features: torch.Tensor,
        spatial_features: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        node_agreement: Optional[torch.Tensor] = None,
    ) -> Data:
        """Build a cohort PyG graph (N nodes) for mini-batch training or cohort evaluation."""
        n_nodes = node_features.shape[0]
        device = node_features.device

        affinity, sim_rad, sim_vis = self.compute_relation_matrices(
            radiomics_features, radiomics_features, spatial_features, spatial_features
        )
        agree = (
            node_agreement.detach().float().to(device).clamp(0.1, 1.0)
            if node_agreement is not None
            else torch.ones(n_nodes, device=device, dtype=torch.float32)
        )

        src_list, dst_list, attr_list = [], [], []

        k = min(self.k_neighbors, max(0, n_nodes - 1))
        if k > 0:
            # Disagreement-aware neighbor ranking during training
            score_mat = affinity * agree.unsqueeze(0) if self.multi_relational else affinity
            masked_aff = score_mat.clone()
            masked_aff.fill_diagonal_(-1.0)
            _, topk_idx = torch.topk(masked_aff, k=k, dim=1)

            dst_nodes = torch.arange(n_nodes, device=device).unsqueeze(1).expand(-1, k).reshape(-1)
            src_nodes = topk_idx.reshape(-1)

            if self.multi_relational:
                e_rad = sim_rad[dst_nodes, src_nodes].clamp(1e-4, 1.0)
                e_vis = sim_vis[dst_nodes, src_nodes].clamp(1e-4, 1.0)
                e_agr = agree[src_nodes].clamp(1e-4, 1.0)
                e_attr = torch.stack([e_rad, e_vis, e_agr], dim=-1)
            else:
                e_attr = affinity[dst_nodes, src_nodes].clamp(1e-4, 1.0).unsqueeze(-1)

            src_list.append(src_nodes)
            dst_list.append(dst_nodes)
            attr_list.append(e_attr)

        if self.add_self_loops or k == 0:
            self_idx = torch.arange(n_nodes, device=device)
            src_list.append(self_idx)
            dst_list.append(self_idx)
            dim = 3 if self.multi_relational else 1
            attr_list.append(torch.ones((n_nodes, dim), device=device, dtype=torch.float32))

        edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0).long()
        edge_attr = torch.cat(attr_list, dim=0).float()

        data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)
        data.num_query_nodes = n_nodes
        if y is not None:
            data.y = y
        return data

    def build_inductive(
        self,
        query_node_features: torch.Tensor,
        query_radiomics: torch.Tensor,
        ref_node_features: torch.Tensor,
        ref_radiomics: torch.Tensor,
        query_visual: Optional[torch.Tensor] = None,
        ref_visual: Optional[torch.Tensor] = None,
        ref_agreement: Optional[torch.Tensor] = None,
    ) -> Data:
        """
        Inductive multi-relational reference-bank graph:
          - Nodes 0 .. Q-1: unseen query nodules
          - Nodes Q .. Q+R-1: frozen training reference bank
          - Edges: top-k reference bank nodes -> query node with [sim_rad, sim_vis, ref_agreement]
        """
        n_q = query_node_features.shape[0]
        n_r = ref_node_features.shape[0]
        device = query_node_features.device

        ref_x = ref_node_features.detach().to(device)
        ref_r = ref_radiomics.detach().to(device)
        ref_v = ref_visual.detach().to(device) if ref_visual is not None else None
        r_agree = (
            ref_agreement.detach().float().to(device).clamp(0.1, 1.0)
            if ref_agreement is not None
            else torch.ones(n_r, device=device, dtype=torch.float32)
        )

        affinity, sim_rad, sim_vis = self.compute_relation_matrices(
            query_radiomics, ref_r, query_visual, ref_v
        )

        src_list, dst_list, attr_list = [], [], []

        k = min(self.k_neighbors, n_r)
        if k > 0:
            # Prefer similar AND high-agreement training reference neighbors
            rank_score = affinity * (0.5 + 0.5 * r_agree.unsqueeze(0)) if self.multi_relational else affinity
            _, topk_idx = torch.topk(rank_score, k=k, dim=1)

            dst_nodes = torch.arange(n_q, device=device).unsqueeze(1).expand(-1, k).reshape(-1)
            ref_local = topk_idx.reshape(-1)
            src_nodes = ref_local + n_q

            if self.multi_relational:
                e_rad = sim_rad[dst_nodes, ref_local].clamp(1e-4, 1.0)
                e_vis = sim_vis[dst_nodes, ref_local].clamp(1e-4, 1.0)
                e_agr = r_agree[ref_local].clamp(1e-4, 1.0)
                e_attr = torch.stack([e_rad, e_vis, e_agr], dim=-1)
            else:
                e_attr = affinity[dst_nodes, ref_local].clamp(1e-4, 1.0).unsqueeze(-1)

            src_list.append(src_nodes)
            dst_list.append(dst_nodes)
            attr_list.append(e_attr)

        all_idx = torch.arange(n_q + n_r, device=device)
        src_list.append(all_idx)
        dst_list.append(all_idx)
        dim = 3 if self.multi_relational else 1
        attr_list.append(torch.ones((n_q + n_r, dim), device=device, dtype=torch.float32))

        x_all = torch.cat([query_node_features, ref_x], dim=0)
        edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0).long()
        edge_attr = torch.cat(attr_list, dim=0).float()

        data = Data(x=x_all, edge_index=edge_index, edge_attr=edge_attr)
        data.num_query_nodes = n_q
        return data