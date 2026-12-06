import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.gat_classifier import GATClassifier
from src.models.graph_builder import RadiomicsGuidedGraphBuilder


def test_graph_builder_shapes_weights_and_gat_attention():
    torch.manual_seed(42)
    n_nodes = 12
    k = 4
    feat_dim = 32
    rad_dim = 16

    node_x = torch.randn(n_nodes, feat_dim, requires_grad=True)
    rad_x = torch.randn(n_nodes, rad_dim)
    coords = torch.randn(n_nodes, 3)

    builder = RadiomicsGuidedGraphBuilder(
        k_neighbors=k,
        radiomics_weight=0.65,
        spatial_weight=0.35,
        add_self_loops=True,
    )
    graph = builder.build(node_features=node_x, radiomics_features=rad_x, spatial_features=coords)

    expected_edges = n_nodes * (k + 1)
    assert graph.x.shape == (n_nodes, feat_dim)
    assert graph.edge_index.shape == (2, expected_edges)
    assert graph.edge_attr.shape == (expected_edges, 1)
    assert torch.all(graph.edge_attr > 0.0) and torch.all(graph.edge_attr <= 1.0)

    # Verify GATv2 consumes edge_attr and emits attention weights
    gat = GATClassifier(
        in_dim=feat_dim,
        hidden_dim=16,
        num_classes=2,
        num_heads=4,
        num_layers=2,
        layer_type="gatv2",
        edge_dim=1,
    )
    logits, attn = gat(graph.x, graph.edge_index, graph.edge_attr, return_attention_weights=True)

    assert logits.shape == (n_nodes, 2)
    assert attn is not None
    edge_idx_out, alpha = attn
    assert edge_idx_out.shape == (2, expected_edges)
    assert alpha.shape == (expected_edges, 4)
    assert torch.isfinite(alpha).all()

    # Verify gradients flow back to node features
    logits.sum().backward()
    assert node_x.grad is not None and torch.isfinite(node_x.grad).all()


def test_graph_builder_handles_single_node():
    builder = RadiomicsGuidedGraphBuilder(k_neighbors=6, add_self_loops=True)
    x = torch.randn(1, 16)
    rad = torch.randn(1, 8)
    graph = builder.build(node_features=x, radiomics_features=rad)

    assert graph.edge_index.shape == (2, 1)
    assert graph.edge_index[0, 0].item() == 0 and graph.edge_index[1, 0].item() == 0
    assert graph.edge_attr.shape == (1, 1)
    assert graph.edge_attr[0, 0].item() == 1.0