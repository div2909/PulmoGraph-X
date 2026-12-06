import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.datasets.ct_loader import load_patch_and_mask
from src.models.pulmograph_x import PulmoGraphX
from src.training.evaluate import evaluate_model_on_split
from src.training.losses import build_loss_fn
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import get_device, seed_everything


def load_split_tensors(
    processed_dir: Path,
    radiomics_csv: Path,
    split_name: str,
) -> Tuple[pd.DataFrame, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """
    Load aligned (split_df, patches, radiomics, coords, feature_names) for train/val/test.
    """
    split_df = pd.read_csv(processed_dir / f"{split_name}_split.csv")
    rad_df = pd.read_csv(radiomics_csv)

    id_cols = ["nodule_id", "patient_id", "split", "label"]
    feature_names = [c for c in rad_df.columns if c not in id_cols]

    merged = split_df.merge(
        rad_df[["nodule_id", "patient_id"] + feature_names],
        on=["nodule_id", "patient_id"],
        how="inner",
    )

    patch_list = [load_patch_and_mask(processed_dir, p)[0] for p in merged["patch_path"]]
    patches = torch.tensor(np.stack(patch_list, axis=0), dtype=torch.float32)
    radiomics = torch.tensor(merged[feature_names].values, dtype=torch.float32)

    if all(col in merged.columns for col in ("coord_x", "coord_y", "coord_z")):
        coords = torch.tensor(merged[["coord_x", "coord_y", "coord_z"]].values, dtype=torch.float32)
    else:
        coords = torch.zeros((len(merged), 3), dtype=torch.float32)

    return merged, patches, radiomics, coords, feature_names


def train_and_evaluate_mode(
    ds_cfg: Dict[str, Any],
    model_cfg: Dict[str, Any],
    mode: str,
    epochs_override: int = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Train a single PulmoGraph-X mode (radiomics_only, cnn_only, or hybrid_gat),
    save best checkpoint & history CSV, and run full test evaluation.
    """
    exp_cfg = model_cfg["experiment"]
    train_cfg = model_cfg["training"]
    unc_cfg = model_cfg["uncertainty"]
    split_cfg = ds_cfg["splits"]

    seed = int(exp_cfg.get("seed", 42))
    seed_everything(seed)
    device = get_device(str(exp_cfg.get("device", "auto")))

    processed_dir = Path(ds_cfg["dataset"]["processed_dir"])
    radiomics_csv = Path(ds_cfg["dataset"]["radiomics_dir"]) / "radiomics_selected.csv"
    ckpt_dir = Path(exp_cfg["checkpoint_dir"])
    metrics_dir = Path(exp_cfg["metrics_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Load all three splits
    train_df, tr_patches, tr_rad, tr_coords, feature_names = load_split_tensors(processed_dir, radiomics_csv, "train")
    val_df, va_patches, va_rad, va_coords, _ = load_split_tensors(processed_dir, radiomics_csv, "val")
    test_df, te_patches, te_rad, te_coords, _ = load_split_tensors(processed_dir, radiomics_csv, "test")

    tr_labels = torch.tensor(train_df["label"].values, dtype=torch.long)
    va_labels = torch.tensor(val_df["label"].values, dtype=torch.long)

    # Drop trailing 1-sample batch so BatchNorm in CNN never crashes during .train()
    eff_batch = min(batch_size, len(train_df))
    drop_last = (len(train_df) > eff_batch) and (len(train_df) % eff_batch == 1)
    train_loader = DataLoader(
        TensorDataset(tr_patches, tr_rad, tr_coords, tr_labels),
        batch_size=eff_batch,
        shuffle=True,
        drop_last=drop_last,
    )

    model = PulmoGraphX(model_cfg, radiomics_dim=len(feature_names), mode=mode).to(device)
    criterion = build_loss_fn(train_cfg, train_df["label"].values, device)

    epochs = int(epochs_override or train_cfg.get("epochs", 60))
    patience = int(train_cfg.get("early_stopping_patience", 12))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_score = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []

    print(f"\n=== Training PulmoGraph-X [{mode}] on {device} (epochs={epochs}, train={len(train_df)}, val={len(val_df)}) ===")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for b_patches, b_rad, b_coords, b_y in train_loader:
            b_patches = b_patches.to(device)
            b_rad = b_rad.to(device)
            b_coords = b_coords.to(device)
            b_y = b_y.to(device)

            optimizer.zero_grad()
            out = model(b_patches, b_rad, b_coords, return_details=False)
            loss = criterion(out["logits"], b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * len(b_y)
            n_seen += len(b_y)

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)

        # Validation step (full validation cohort)
        model.eval()
        with torch.no_grad():
            val_out = model(va_patches.to(device), va_rad.to(device), va_coords.to(device), return_details=False)
            val_loss = float(criterion(val_out["logits"], va_labels.to(device)).item())
            val_probs = torch.softmax(val_out["logits"], dim=-1)[:, 1].cpu().numpy()

        val_metrics = compute_classification_metrics(val_df["label"].values, val_probs)
        val_auc = val_metrics["roc_auc"]
        score = val_auc if np.isfinite(val_auc) else val_metrics["f1"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_roc_auc": val_auc,
                "val_accuracy": val_metrics["accuracy"],
                "val_f1": val_metrics["f1"],
                "val_ece": val_metrics["ece"],
            }
        )

        # Track best checkpoint (higher AUC, or equal AUC with lower val_loss)
        improved = (score > best_score + 1e-4) or (
            abs(score - best_score) <= 1e-4 and val_loss < best_val_loss - 1e-4
        )
        if improved:
            best_score = score
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or improved:
            print(
                f"[{mode}] Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_AUC={val_auc:.4f} | val_F1={val_metrics['f1']:.4f}"
                + (" *" if improved else "")
            )

        if epochs_no_improve >= patience:
            print(f"[{mode}] Early stopping at epoch {epoch} (best epoch={best_epoch}, best val score={best_score:.4f}).")
            break

    # Restore best weights and save checkpoint
    model.load_state_dict(best_state)
    ckpt_path = ckpt_dir / f"pulmograph_x_{mode}.pt"
    torch.save(
        {
            "mode": mode,
            "model_state_dict": best_state,
            "radiomics_dim": len(feature_names),
            "feature_names": feature_names,
            "model_cfg": model_cfg,
            "best_epoch": best_epoch,
            "best_val_score": float(best_score),
        },
        ckpt_path,
    )

    # Persist training curve CSV
    pd.DataFrame(history).to_csv(metrics_dir / f"history_{mode}.csv", index=False)

    # Full test evaluation with MC-dropout uncertainty & borderline breakdown
    test_report, test_pred_df = evaluate_model_on_split(
        model=model,
        split_df=test_df,
        patches=te_patches,
        radiomics=te_rad,
        coords=te_coords,
        device=device,
        mc_passes=int(unc_cfg.get("mc_dropout_passes", 25)),
        entropy_threshold=float(unc_cfg.get("entropy_threshold", 0.45)),
        rating_col=split_cfg["rating_col"],
        borderline_low=float(split_cfg["borderline_low"]),
        borderline_high=float(split_cfg["borderline_high"]),
    )

    test_pred_df.to_csv(metrics_dir / f"test_predictions_{mode}.csv", index=False)
    with open(metrics_dir / f"test_report_{mode}.json", "w", encoding="utf-8") as f:
        json.dump(test_report, f, indent=2)

    ov = test_report["overall"]
    print(
        f"[{mode}] TEST -> AUC={ov['roc_auc']:.4f} | Acc={ov['accuracy']:.4f} | "
        f"Sens={ov['sensitivity']:.4f} | Spec={ov['specificity']:.4f} | "
        f"F1={ov['f1']:.4f} | ECE={ov['ece']:.4f} | "
        f"Uncertain={test_report['uncertain_fraction'] * 100:.1f}%"
    )

    return {
        "mode": mode,
        "checkpoint": str(ckpt_path),
        "best_epoch": best_epoch,
        "report": test_report,
        "predictions": test_pred_df,
    }