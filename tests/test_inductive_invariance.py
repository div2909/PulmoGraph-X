import copy
from pathlib import Path

import torch
import yaml

from src.models.graph_builder import RadiomicsGuidedGraphBuilder
from src.models.pulmograph_x import PulmoGraphX
from src.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]


def test_single_node_affinity_has_no_nans():
    builder = RadiomicsGuidedGraphBuilder(k_neighbors=4)
    rad = torch.randn(1, 16)
    aux = torch.randn(1, 32)
    aff = builder.compute_affinity_matrix(rad, aux)
    assert aff.shape == (1, 1)
    assert torch.isfinite(aff).all()


def test_inductive_reference_bank_batch_invariance():
    """Verify 1-nodule inference produces identical logits to full-batch inference."""
    seed_everything(42)
    with open(ROOT / "configs/model_gat.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    cfg["model"]["cnn_pretrained"] = False

    tr_patches = torch.rand(12, 3, 64, 64)
    tr_rad = torch.randn(12, 16)
    te_patches = torch.rand(6, 3, 64, 64)
    te_rad = torch.randn(6, 16)

    for mode in ("hybrid_gat", "cnn_gat"):
        model = PulmoGraphX(cfg, radiomics_dim=16, mode=mode)
        model.eval()
        model.fit_reference_bank(tr_patches, tr_rad, device=torch.device("cpu"))

        with torch.no_grad():
            batch_logits = model(te_patches, te_rad, return_details=False)["logits"]
            single_logits = model(te_patches[:1], te_rad[:1], return_details=False)["logits"]

        max_diff = float(torch.max(torch.abs(batch_logits[:1] - single_logits)).item())
        assert max_diff < 1e-4, f"Mode {mode} violated inductive invariance: diff={max_diff}"


def test_all_five_ablation_modes_forward():
    seed_everything(42)
    with open(ROOT / "configs/model_gat.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    cfg["model"]["cnn_pretrained"] = False

    patches = torch.rand(4, 3, 64, 64)
    rad = torch.randn(4, 16)

    for mode in PulmoGraphX.VALID_MODES:
        model = PulmoGraphX(cfg, radiomics_dim=16, mode=mode)
        model.eval()
        with torch.no_grad():
            out = model(patches, rad, return_details=True)
        assert out["logits"].shape == (4, 2)
        assert torch.isfinite(out["logits"]).all()