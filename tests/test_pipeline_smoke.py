import copy
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ct_loader import generate_synthetic_dataset
from src.datasets.splits import create_patient_grouped_splits, save_splits
from src.explainability.gradcam import NoduleGradCAM
from src.explainability.graph_attention import extract_top_k_gat_neighbors
from src.explainability.shap_explainer import RadiomicsSHAPExplainer
from src.explainability.uncertainty import estimate_mc_dropout_uncertainty
from src.models.pulmograph_x import PulmoGraphX
from src.radiomics.extractor import RadiomicsExtractor
from src.radiomics.selector import RadiomicsFeatureSelector
from src.training.train import load_split_tensors, train_and_evaluate_mode
from src.utils.perturbations import perturb_mask
from src.utils.seed import seed_everything


def test_end_to_end_synthetic_smoke(tmp_path: Path):
    """End-to-end smoke test: synthetic data -> splits -> radiomics -> train -> eval -> explain."""
    seed_everything(42)

    with open(ROOT / "configs/dataset_lidc.yaml", "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(ROOT / "configs/radiomics.yaml", "r", encoding="utf-8") as f:
        rad_cfg = yaml.safe_load(f)
    with open(ROOT / "configs/model_gat.yaml", "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    # Redirect all outputs into isolated tmp_path and keep synthetic size tiny for fast CI
    ds_cfg = copy.deepcopy(ds_cfg)
    ds_cfg["dataset"]["processed_dir"] = str(tmp_path / "processed")
    ds_cfg["dataset"]["radiomics_dir"] = str(tmp_path / "radiomics")
    ds_cfg["synthetic"]["num_patients"] = 24
    ds_cfg["synthetic"]["nodules_per_patient_min"] = 1
    ds_cfg["synthetic"]["nodules_per_patient_max"] = 2

    rad_cfg = copy.deepcopy(rad_cfg)
    # Use fast fallback backend in smoke test so pytest finishes in seconds
    rad_cfg["extraction"]["use_pyradiomics"] = False
    rad_cfg["selection"]["max_features"] = 10

    model_cfg = copy.deepcopy(model_cfg)
    model_cfg["experiment"]["checkpoint_dir"] = str(tmp_path / "checkpoints")
    model_cfg["experiment"]["metrics_dir"] = str(tmp_path / "metrics")
    model_cfg["experiment"]["explanations_dir"] = str(tmp_path / "explanations")
    model_cfg["experiment"]["device"] = "cpu"
    model_cfg["training"]["epochs"] = 2
    model_cfg["uncertainty"]["mc_dropout_passes"] = 5

    # 1. Generate synthetic data + leakage-free splits
    meta_df = generate_synthetic_dataset(ds_cfg)
    train_df, val_df, test_df = create_patient_grouped_splits(meta_df, seed=42)
    processed_dir = Path(ds_cfg["dataset"]["processed_dir"])
    save_splits(train_df, val_df, test_df, processed_dir)

    # 2. Extract & train-only select radiomics
    splits_df = pd.read_csv(processed_dir / "splits_all.csv")
    extractor = RadiomicsExtractor(rad_cfg)
    raw_df = extractor.extract_dataset(splits_df, processed_dir, show_progress=False)
    merged = splits_df[["nodule_id", "patient_id", "split", "label"]].merge(
        raw_df, on=["nodule_id", "patient_id"], how="inner"
    )
    feat_cols = [c for c in raw_df.columns if c not in ("nodule_id", "patient_id")]

    tr_mask = merged["split"] == "train"
    selector = RadiomicsFeatureSelector(rad_cfg)
    selector.fit(merged.loc[tr_mask, feat_cols], merged.loc[tr_mask, "label"].values)
    selected_scaled = selector.transform(merged[feat_cols])

    radiomics_dir = Path(ds_cfg["dataset"]["radiomics_dir"])
    radiomics_dir.mkdir(parents=True, exist_ok=True)
    out_rad = pd.concat(
        [merged[["nodule_id", "patient_id", "split", "label"]].reset_index(drop=True), selected_scaled.reset_index(drop=True)],
        axis=1,
    )
    out_rad.to_csv(radiomics_dir / "radiomics_selected.csv", index=False)

    # 3. Train & evaluate hybrid_gat
    res = train_and_evaluate_mode(ds_cfg, model_cfg, mode="hybrid_gat", epochs_override=2, batch_size=16)
    ckpt_path = Path(res["checkpoint"])
    assert ckpt_path.exists()
    assert 0.0 <= res["report"]["overall"]["accuracy"] <= 1.0

    # 4. Reload checkpoint & run all 4 explainability pillars + mask perturbation
    device = torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PulmoGraphX(ckpt["model_cfg"], radiomics_dim=int(ckpt["radiomics_dim"]), mode="hybrid_gat").to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, _, tr_rad, _, feature_names = load_split_tensors(processed_dir, radiomics_dir / "radiomics_selected.csv", "train")
    te_df, te_patches, te_rad, te_coords, _ = load_split_tensors(processed_dir, radiomics_dir / "radiomics_selected.csv", "test")

    # (a) Uncertainty
    unc = estimate_mc_dropout_uncertainty(model, te_patches, te_rad, te_coords, device, mc_passes=4)
    assert len(unc["triage_flags"]) == len(te_df)

    # (b) Grad-CAM++
    cam = NoduleGradCAM(model).generate(te_patches, te_rad, te_coords, target_idx=0, method="gradcam++", device=device)
    assert cam.shape == (64, 64)
    assert np.isfinite(cam).all()

    # (c) SHAP
    shap_exp = RadiomicsSHAPExplainer(model, feature_names, tr_rad.numpy(), device=device, max_background=8)
    shap_df, _ = shap_exp.explain_local(te_patches, te_rad, te_coords, target_idx=0, nsamples=20)
    assert len(shap_df) == len(feature_names)

    # (d) GAT neighbor attention
    with torch.no_grad():
        det_out = model(te_patches, te_rad, te_coords, return_details=True)
    neighbors_df, self_attn = extract_top_k_gat_neighbors(det_out, te_df, target_idx=0, top_k=3)
    assert self_attn >= 0.0
    assert len(neighbors_df) <= 3

    # (e) Perturbation safeguard sanity check
    dummy_mask = np.zeros((32, 32), dtype=np.uint8)
    dummy_mask[14:18, 14:18] = 1
    assert perturb_mask(dummy_mask, mode="erode", radius=2).sum() > 0