from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GATv2Conv


class GATClassifier(nn.Module):
    """
    Multi-head GAT / GATv2 classifier with edge-weight conditioning (edge_dim=1),
    LayerNorm, residual connections, and optional attention weight export.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_classes: int = 2,
        num_heads: int = 4,
        num_layers: int = 2,
        layer_type: str = "gatv2",
        dropout: float = 0.30,
        attention_dropout: float = 0.20,
        edge_dim: int = 1,
    ):
        super().__init__()
        self.layer_type = layer_type.lower()
        self.num_layers = max(1, int(num_layers))
        self.dropout = float(dropout)

        ConvCls = GATv2Conv if self.layer_type == "gatv2" else GATConv

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.res_projs = nn.ModuleList()

        cur_dim = in_dim
        for layer_idx in range(self.num_layers):
            is_last = layer_idx == (self.num_layers - 1)
            concat = not is_last
            out_dim = hidden_dim * num_heads if concat else hidden_dim

            # add_self_loops=False because RadiomicsGuidedGraphBuilder explicitly controls self-loops
            conv = ConvCls(
                in_channels=cur_dim,
                out_channels=hidden_dim,
                heads=num_heads,
                concat=concat,
                dropout=attention_dropout,
                edge_dim=edge_dim,
                add_self_loops=False,
            )
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(out_dim))
            self.res_projs.append(nn.Linear(cur_dim, out_dim) if cur_dim != out_dim else nn.Identity())
            cur_dim = out_dim

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(cur_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Returns:
            logits: (N, num_classes)
            attn_weights: None or (edge_index_out, alpha) from the final GAT layer,
                          where alpha has shape (E, num_heads).
        """
        h = x
        last_attn = None

        for idx, (conv, norm, res_proj) in enumerate(zip(self.convs, self.norms, self.res_projs)):
            is_last = idx == (self.num_layers - 1)
            h_res = res_proj(h)

            if is_last and return_attention_weights:
                h_out, last_attn = conv(
                    h,
                    edge_index,
                    edge_attr=edge_attr,
                    return_attention_weights=True,
                )
            else:
                h_out = conv(h, edge_index, edge_attr=edge_attr)

            h = norm(h_out + h_res)
            h = F.elu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        logits = self.classifier(h)
        return logits, last_attn