import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.datasets.ct_loader import load_patch_and_mask
from src.explainability.uncertainty import estimate_mc_dropout_uncertainty
from src.models.pulmograph_x import PulmoGraphX, coral_ordinal_loss
from src.training.losses import build_loss_fn
from src.utils.calibration import (
    augment_ct_batch,
    fit_temperature,
    predict_logits_4view_tta,
    tune_precision_accuracy_threshold,
)
from src.utils.disagreement import enrich_with_annotator_disagreement
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import get_device, seed_everything

META_COLS = {"nodule_id", "patient_id", "split", "label"}


def load_split_tensors(
    processed_dir: Path,
    radiomics_csv: Path,
    split: str,
) -> Tuple[pd.DataFrame, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """
    Load aligned CT patches, selected radiomics features, and 3D coordinates
    for a given split ('train', 'val', or 'test').
    """
    processed_dir = Path(processed_dir)
    radiomics_csv = Path(radiomics_csv)

    split_csv = processed_dir / f"{split}_split.csv"
    if not split_csv.exists():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")
    if not radiomics_csv.exists():
        raise FileNotFoundError(f"Selected radiomics CSV not found: {radiomics_csv}")

    split_df = pd.read_csv(split_csv)
    rad_df = pd.read_csv(radiomics_csv)

    split_df["nodule_id"] = split_df["nodule_id"].astype(str)
    rad_df["nodule_id"] = rad_df["nodule_id"].astype(str)

    feature_names = [c for c in rad_df.columns if c not in META_COLS]
    if not feature_names:
        raise ValueError(f"No radiomics feature columns found in {radiomics_csv}")

    merged = split_df.merge(
        rad_df[["nodule_id"] + feature_names],
        on="nodule_id",
        how="inner",
        validate="one_to_one",
    ).reset_index(drop=True)

    if merged.empty:
        raise RuntimeError(f"No matching nodules between {split_csv} and {radiomics_csv}.")

    patches_list = []
    for rel_path in merged["patch_path"]:
        patch_np, _ = load_patch_and_mask(processed_dir, rel_path)
        patches_list.append(patch_np)

    patches_t = torch.tensor(np.stack(patches_list, axis=0), dtype=torch.float32)
    rad_t = torch.tensor(merged[feature_names].to_numpy(dtype=np.float32), dtype=torch.float32)

    if all(c in merged.columns for c in ("coord_x", "coord_y", "coord_z")):
        coords_np = merged[["coord_x", "coord_y", "coord_z"]].to_numpy(dtype=np.float32)
    else:
        coords_np = np.zeros((len(merged), 3), dtype=np.float32)
    coords_t = torch.tensor(coords_np, dtype=torch.float32)

    meta_df = merged.drop(columns=feature_names).copy()
    return meta_df, patches_t, rad_t, coords_t, feature_names


def _compute_cohort_breakdown(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    triage_flags: List[str],
    split_cfg: Dict[str, Any],
    threshold: float,
) -> Dict[str, Any]:
    """Compute overall, high-confidence, clear, borderline (~3), and subsolid metrics."""
    overall = compute_classification_metrics(y_true, probs, threshold=threshold)

    is_uncertain = np.array(["High Uncertainty" in f for f in triage_flags], dtype=bool)
    uncertain_frac = float(np.mean(is_uncertain)) if len(is_uncertain) > 0 else float("nan")
    retained_frac = float(1.0 - uncertain_frac) if np.isfinite(uncertain_frac) else float("nan")

    high_conf_mask = ~is_uncertain
    if int(np.sum(high_conf_mask)) > 0:
        hc_m = compute_classification_metrics(
            y_true[high_conf_mask], probs[high_conf_mask], threshold=threshold
        )
    else:
        hc_m = compute_classification_metrics(
            np.array([], dtype=np.int64), np.array([], dtype=np.float64), threshold=threshold
        )

    overall["uncertain_frac"] = uncertain_frac
    overall["uncertain_fraction"] = uncertain_frac
    overall["high_conf_acc"] = hc_m["accuracy"]

    high_confidence = {
        **hc_m,
        "uncertain_fraction": uncertain_frac,
        "uncertain_frac": uncertain_frac,
        "flagged_fraction": uncertain_frac,
        "retained_fraction": retained_frac,
        "coverage": retained_frac,
        "uncertain_count": int(np.sum(is_uncertain)),
        "total_count": int(len(y_true)),
    }

    rating_col = str(split_cfg.get("rating_col", "malignancy_rating"))
    low = float(split_cfg.get("borderline_low", 2.5))
    high = float(split_cfg.get("borderline_high", 3.5))

    if rating_col in test_df.columns:
        ratings = pd.to_numeric(test_df[rating_col], errors="coerce").to_numpy()
        border_mask = (ratings >= low) & (ratings <= high)
        clear_mask = ~border_mask & np.isfinite(ratings)
    else:
        border_mask = np.zeros(len(test_df), dtype=bool)
        clear_mask = np.ones(len(test_df), dtype=bool)

    clear_metrics = compute_classification_metrics(
        y_true[clear_mask], probs[clear_mask], threshold=threshold
    )
    borderline_metrics = compute_classification_metrics(
        y_true[border_mask], probs[border_mask], threshold=threshold
    )

    if "is_subsolid" in test_df.columns:
        sub_mask = test_df["is_subsolid"].to_numpy(dtype=np.int64) == 1
    else:
        sub_mask = np.zeros(len(test_df), dtype=bool)
    subsolid_metrics = compute_classification_metrics(
        y_true[sub_mask], probs[sub_mask], threshold=threshold
    )

    return {
        "overall": overall,
        "high_confidence": high_confidence,
        "clear_only": clear_metrics,
        "borderline": borderline_metrics,
        "subsolid_mimics": subsolid_metrics,
    }


def train_and_evaluate_mode(
    ds_cfg: Dict[str, Any],
    model_cfg: Dict[str, Any],
    mode: str,
    epochs_override: Optional[int] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Train one PulmoGraph-X ablation mode ('radiomics_only', 'cnn_only', 'cnn_radiomics',
    'cnn_gat', or 'hybrid_gat') with train-only CT augmentation, multi-relational
    disagreement-aware inductive reference bank, joint binary + CORAL ordinal 1-5 loss,
    validation temperature scaling, and validation-tuned thresholding.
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

    train_df, tr_patches, tr_rad, tr_coords, feature_names = load_split_tensors(
        processed_dir, radiomics_csv, "train"
    )
    val_df, va_patches, va_rad, va_coords, _ = load_split_tensors(
        processed_dir, radiomics_csv, "val"
    )
    test_df, te_patches, te_rad, te_coords, _ = load_split_tensors(
        processed_dir, radiomics_csv, "test"
    )

    train_df = enrich_with_annotator_disagreement(train_df)
    val_df = enrich_with_annotator_disagreement(val_df)
    test_df = enrich_with_annotator_disagreement(test_df)

    tr_y = train_df["label"].to_numpy(dtype=np.int64)
    va_y = val_df["label"].to_numpy(dtype=np.int64)
    te_y = test_df["label"].to_numpy(dtype=np.int64)

    tr_ord = torch.tensor(train_df["ordinal_label"].to_numpy(dtype=np.int64), dtype=torch.long)
    tr_agr = torch.tensor(train_df["agreement_weight"].to_numpy(dtype=np.float32), dtype=torch.float32)

    cfg_copy = copy.deepcopy(model_cfg)
    cfg_copy["model"]["mode"] = mode

    model = PulmoGraphX(cfg_copy, radiomics_dim=len(feature_names), mode=mode).to(device)
    model.clear_reference_bank()
    criterion = build_loss_fn(train_cfg, tr_y, device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    epochs = int(epochs_override) if epochs_override is not None else int(train_cfg.get("epochs", 60))
    patience = int(train_cfg.get("early_stopping_patience", 12))

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    tr_labels = torch.tensor(tr_y, dtype=torch.long)
    va_labels = torch.tensor(va_y, dtype=torch.long)

    eff_batch = min(int(batch_size), len(tr_y))
    drop_last = (len(tr_y) > eff_batch) and (len(tr_y) % eff_batch == 1)
    loader = DataLoader(
        TensorDataset(tr_patches, tr_rad, tr_coords, tr_labels, tr_ord, tr_agr),
        batch_size=eff_batch,
        shuffle=True,
        drop_last=drop_last,
    )

    best_score = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: List[Dict[str, float]] = []

    print(f"\n================ Training PulmoGraph-X [{mode}] (epochs={epochs}, device={device}) ================")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for b_patches, b_rad, b_coords, b_y, b_ord, b_agr in loader:
            b_patches = b_patches.to(device)
            b_rad = b_rad.to(device)
            b_coords = b_coords.to(device)
            b_y = b_y.to(device)
            b_ord = b_ord.to(device)
            b_agr = b_agr.to(device)

            # Train-only per-sample spatial & intensity CT augmentation
            if mode in ("cnn_only", "cnn_radiomics", "cnn_gat", "hybrid_gat"):
                b_patches = augment_ct_batch(b_patches)

            optimizer.zero_grad()
            out = model(
                b_patches,
                b_rad,
                b_coords,
                return_details=False,
                node_agreement=b_agr,
            )
            loss = criterion(out["logits"], b_y) + 0.35 * coral_ordinal_loss(
                out["ordinal_cum_logits"], b_ord
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)

        model.eval()
        with torch.no_grad():
            va_out = model(
                va_patches.to(device),
                va_rad.to(device),
                va_coords.to(device),
                return_details=False,
            )
            val_loss = float(criterion(va_out["logits"], va_labels.to(device)).item())
            va_probs = torch.softmax(va_out["logits"], dim=-1)[:, 1].cpu().numpy()

        va_m = compute_classification_metrics(va_y, va_probs)
        score = (
            va_m["roc_auc"]
            if np.isfinite(va_m["roc_auc"])
            else (va_m["f1"] if np.isfinite(va_m["f1"]) else va_m["accuracy"])
        )

        improved = (score > best_score + 1e-4) or (
            abs(score - best_score) <= 1e-4 and val_loss < best_val_loss - 1e-4
        )
        if improved:
            best_score = float(score)
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_roc_auc": va_m["roc_auc"],
                "val_f1": va_m["f1"],
            }
        )

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"[{mode}] Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_AUC={va_m['roc_auc']:.4f} | val_F1={va_m['f1']:.4f}"
                + (" *" if improved else "")
            )

        if no_improve >= patience:
            print(
                f"[{mode}] Early stopped at epoch {epoch} "
                f"(best_epoch={best_epoch}, best_val_score={best_score:.4f})."
            )
            break

    # Restore best checkpoint weights and build frozen inductive training reference bank
    model.load_state_dict(best_state)
    model.eval()
    ref_bank = None
    if mode in ("hybrid_gat", "cnn_gat"):
        ref_bank = model.fit_reference_bank(
            tr_patches, tr_rad, device=device, train_agreement=tr_agr
        )

    # Post-hoc validation temperature scaling + precision/accuracy threshold tuning (zero test leakage)
    val_tta_logits = predict_logits_4view_tta(model, va_patches, va_rad, va_coords, device)
    temperature = fit_temperature(val_tta_logits, va_y)
    val_cal_probs = torch.softmax(val_tta_logits / temperature, dim=-1)[:, 1].numpy()
    best_threshold, val_thresh_stats = tune_precision_accuracy_threshold(va_y, val_cal_probs, beta=0.7)
    print(
        f"[{mode}] Validation calibration -> T={temperature:.2f}, "
        f"threshold={best_threshold:.3f} (val_stats={val_thresh_stats})"
    )

    ckpt_path = ckpt_dir / f"pulmograph_x_{mode}.pt"
    torch.save(
        {
            "mode": mode,
            "best_epoch": best_epoch,
            "radiomics_dim": len(feature_names),
            "feature_names": feature_names,
            "model_cfg": cfg_copy,
            "model_state_dict": best_state,
            "temperature": temperature,
            "best_threshold": best_threshold,
            "reference_bank": ref_bank,
        },
        ckpt_path,
    )

    # Test evaluation: temperature-calibrated MC-Dropout uncertainty + 4-view TTA probabilities
    mc_passes = int(unc_cfg.get("mc_dropout_passes", 25))
    ent_thresh = float(unc_cfg.get("entropy_threshold", 0.75))
    mc_out = estimate_mc_dropout_uncertainty(
        model=model,
        patches=te_patches,
        radiomics=te_rad,
        coords=te_coords,
        device=device,
        mc_passes=mc_passes,
        entropy_threshold=ent_thresh,
        temperature=temperature,
        decision_threshold=best_threshold,
    )

    te_tta_logits = predict_logits_4view_tta(model, te_patches, te_rad, te_coords, device)
    te_cal_probs = torch.softmax(te_tta_logits / temperature, dim=-1)[:, 1].numpy()

    with torch.no_grad():
        te_det = model(
            te_patches.to(device),
            te_rad.to(device),
            te_coords.to(device),
            return_details=False,
        )
        ord_p = te_det["ordinal_probs"].cpu().numpy()
        exp_r = te_det["expected_rating"].cpu().numpy()

    breakdown = _compute_cohort_breakdown(
        test_df=test_df,
        y_true=te_y,
        probs=te_cal_probs,
        triage_flags=mc_out["triage_flags"],
        split_cfg=split_cfg,
        threshold=best_threshold,
    )

    test_report = {
        "mode": mode,
        "best_epoch": best_epoch,
        "temperature": temperature,
        "best_threshold": best_threshold,
        "uncertain_fraction": breakdown["overall"]["uncertain_fraction"],
        "uncertain_frac": breakdown["overall"]["uncertain_frac"],
        "retained_fraction": breakdown["high_confidence"]["retained_fraction"],
        "uncertain_count": breakdown["high_confidence"]["uncertain_count"],
        "mean_entropy": breakdown["overall"]["mean_entropy"],
        **breakdown,
    }
    report_path = metrics_dir / f"test_report_{mode}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(test_report, f, indent=2)

    pred_df = test_df.copy()
    pred_df["prob_malignant"] = te_cal_probs
    pred_df["prob_mc_mean"] = mc_out["mean_probs"]
    pred_df["mc_std"] = mc_out["std_probs"]
    pred_df["predictive_entropy"] = mc_out["predictive_entropy"]
    pred_df["aleatoric_entropy"] = mc_out["aleatoric_entropy"]
    pred_df["epistemic_mi"] = mc_out["epistemic_mi"]
    pred_df["pred_label"] = (te_cal_probs >= best_threshold).astype(int)
    pred_df["triage_flag"] = mc_out["triage_flags"]
    pred_df["rationale"] = mc_out["rationales"]
    for k in range(5):
        pred_df[f"ordinal_p{k + 1}"] = ord_p[:, k]
    pred_df["ordinal_pred_class"] = np.argmax(ord_p, axis=1)
    pred_df["expected_rating"] = exp_r
    pred_df.to_csv(metrics_dir / f"test_predictions_{mode}.csv", index=False)

    overall = breakdown["overall"]
    summary_row = {
        "mode": mode,
        "best_epoch": best_epoch,
        "temperature": temperature,
        "best_threshold": best_threshold,
        "test_roc_auc": overall["roc_auc"],
        "test_pr_auc": overall["pr_auc"],
        "test_accuracy": overall["accuracy"],
        "test_precision": overall["precision"],
        "test_sensitivity": overall["sensitivity"],
        "test_specificity": overall["specificity"],
        "test_f1": overall["f1"],
        "test_ece": overall["ece"],
        "mean_entropy": overall["mean_entropy"],
        "uncertain_frac": overall["uncertain_frac"],
        "high_conf_acc": overall["high_conf_acc"],
        "borderline_acc": breakdown["borderline"]["accuracy"],
    }

    print(
        f"[{mode}] Test Results -> AUC={overall['roc_auc']:.4f} | PR-AUC={overall['pr_auc']:.4f} | "
        f"Acc={overall['accuracy']:.4f} | Prec={overall['precision']:.4f} | "
        f"F1={overall['f1']:.4f} | ECE={overall['ece']:.4f}"
    )

    return {
        "mode": mode,
        "best_epoch": best_epoch,
        "checkpoint": str(ckpt_path),
        "checkpoint_path": str(ckpt_path),
        "temperature": temperature,
        "best_threshold": best_threshold,
        "history": history,
        "report": test_report,
        "test_report": test_report,
        "test_metrics": overall,
        "summary": summary_row,
        "predictions": pred_df,
    }