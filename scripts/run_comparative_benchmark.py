import argparse
import copy
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.baselines import (
    CNN3DRadiomicsFusion,
    RGGANetBaseline,
    RadiomicsGATBaseline,
    ResNet3DClassifier,
)
from src.models.pulmograph_x import PulmoGraphX
from src.training.losses import build_loss_fn
from src.training.train import load_split_tensors, train_and_evaluate_mode
from src.utils.calibration import (
    augment_ct_batch,
    fit_temperature,
    predict_logits_4view_tta,
    tune_validation_threshold,
)
from src.utils.metrics import (
    bootstrap_metric_cis,
    compute_classification_metrics,
    mcnemar_exact_pvalue,
)
from src.utils.seed import get_device, seed_everything


def train_eval_torch_baseline(
    name: str,
    model: torch.nn.Module,
    tr_patches: torch.Tensor,
    tr_rad: torch.Tensor,
    tr_y: np.ndarray,
    va_patches: torch.Tensor,
    va_rad: torch.Tensor,
    va_y: np.ndarray,
    te_patches: torch.Tensor,
    te_rad: torch.Tensor,
    train_cfg: Dict,
    device: torch.device,
    epochs: int,
    batch_size: int = 32,
    use_img_aug: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fair trainer returning calibrated (val_probs, test_probs) using val temperature scaling."""
    model = model.to(device)
    criterion = build_loss_fn(train_cfg, tr_y, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    patience = int(train_cfg.get("early_stopping_patience", 12))

    tr_labels = torch.tensor(tr_y, dtype=torch.long)
    va_labels = torch.tensor(va_y, dtype=torch.long)

    eff_batch = min(batch_size, len(tr_y))
    drop_last = (len(tr_y) > eff_batch) and (len(tr_y) % eff_batch == 1)
    loader = DataLoader(
        TensorDataset(tr_patches, tr_rad, tr_labels),
        batch_size=eff_batch,
        shuffle=True,
        drop_last=drop_last,
    )

    best_score = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    print(f"\n--- Training Baseline: {name} (epochs={epochs}, img_aug={use_img_aug}) ---")
    for epoch in range(1, epochs + 1):
        model.train()
        for b_p, b_r, b_y in loader:
            b_p, b_r, b_y = b_p.to(device), b_r.to(device), b_y.to(device)
            if use_img_aug:
                b_p = augment_ct_batch(b_p)
            optimizer.zero_grad()
            logits = model(b_p, b_r)
            loss = criterion(logits, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(va_patches.to(device), va_rad.to(device))
            va_loss = float(criterion(va_logits, va_labels.to(device)).item())
            va_probs = torch.softmax(va_logits, dim=-1)[:, 1].cpu().numpy()

        va_m = compute_classification_metrics(va_y, va_probs)
        score = va_m["roc_auc"] if np.isfinite(va_m["roc_auc"]) else va_m["f1"]

        improved = (score > best_score + 1e-4) or (
            abs(score - best_score) <= 1e-4 and va_loss < best_val_loss - 1e-4
        )
        if improved:
            best_score = score
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"[{name}] Epoch {epoch:02d}/{epochs:02d} | "
                f"val_loss={va_loss:.4f} | val_AUC={va_m['roc_auc']:.4f}"
                + (" *" if improved else "")
            )

        if no_improve >= patience:
            print(f"[{name}] Early stopped at epoch {epoch} (best val_AUC={best_score:.4f}).")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_logits = model(va_patches.to(device), va_rad.to(device)).cpu()
        te_logits = model(te_patches.to(device), te_rad.to(device)).cpu()

    temp = fit_temperature(va_logits, va_y)
    va_cal = torch.softmax(va_logits / temp, dim=-1)[:, 1].numpy()
    te_cal = torch.softmax(te_logits / temp, dim=-1)[:, 1].numpy()
    return va_cal, te_cal


def plot_roc_and_pr_curves(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    ax_roc = axes[0]
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    for name, probs in model_probs.items():
        m = compute_classification_metrics(y_true, probs)
        fpr, tpr, _ = roc_curve(y_true, probs)
        lw = 2.8 if "PulmoGraph-X" in name else 1.5
        ax_roc.plot(fpr, tpr, linewidth=lw, label=f"{name} (AUC={m['roc_auc']:.3f})")
    ax_roc.set_title("Table 1 — Comparative ROC Curves (Fair Evaluation)", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(alpha=0.25)

    ax_pr = axes[1]
    prevalence = float(np.mean(y_true))
    ax_pr.axhline(prevalence, color="k", linestyle="--", alpha=0.4, label=f"Baseline ({prevalence:.2f})")
    for name, probs in model_probs.items():
        m = compute_classification_metrics(y_true, probs)
        prec, rec, _ = precision_recall_curve(y_true, probs)
        lw = 2.8 if "PulmoGraph-X" in name else 1.5
        ax_pr.plot(rec, prec, linewidth=lw, label=f"{name} (PR-AUC={m['pr_auc']:.3f})")
    ax_pr.set_title("Table 1 — Comparative Precision-Recall Curves", fontweight="bold")
    ax_pr.set_xlabel("Recall / Sensitivity")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left", fontsize=8)
    ax_pr.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair Table 1 comparative benchmark (8 models, uniform val tuning).")
    parser.add_argument("--dataset-config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_gat.yaml")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--thresh-mode",
        type=str,
        default="f1",
        choices=("f1", "youden", "fbeta", "fixed"),
        help="Validation threshold selection applied identically to ALL 8 models.",
    )
    parser.add_argument("--retrain-proposed", action="store_true")
    args = parser.parse_args()

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    seed = int(model_cfg["experiment"].get("seed", 42))
    seed_everything(seed)
    device = get_device(str(model_cfg["experiment"].get("device", "auto")))

    processed_dir = Path(ds_cfg["dataset"]["processed_dir"])
    radiomics_csv = Path(ds_cfg["dataset"]["radiomics_dir"]) / "radiomics_selected.csv"
    ckpt_dir = Path(model_cfg["experiment"]["checkpoint_dir"])
    metrics_dir = Path(model_cfg["experiment"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_df, tr_patches, tr_rad, tr_coords, feat_names = load_split_tensors(processed_dir, radiomics_csv, "train")
    val_df, va_patches, va_rad, va_coords, _ = load_split_tensors(processed_dir, radiomics_csv, "val")
    test_df, te_patches, te_rad, te_coords, _ = load_split_tensors(processed_dir, radiomics_csv, "test")

    X_tr, y_tr = tr_rad.numpy(), train_df["label"].values.astype(int)
    X_va, y_va = va_rad.numpy(), val_df["label"].values.astype(int)
    X_te, y_te = te_rad.numpy(), test_df["label"].values.astype(int)
    rad_dim = len(feat_names)
    k_neighbors = int(model_cfg["graph"].get("k_neighbors", 4))

    val_probs_map: Dict[str, np.ndarray] = {}
    test_probs_map: Dict[str, np.ndarray] = {}

    purposes = {
        "Random Forest": "Radiomics baseline",
        "SVM": "Traditional ML baseline",
        "XGBoost": "Boosted radiomics baseline",
        "3D ResNet": "Deep-learning baseline",
        "3D CNN + Radiomics": "Feature fusion baseline",
        "GAT": "Graph-learning baseline",
        "RGGA-Net-inspired baseline": "Closely related graph/radiomics comparison",
        "Proposed PulmoGraph-X": "Complete proposed framework (inductive GAT)",
    }

    # 1. Random Forest
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=seed)
    rf.fit(X_tr, y_tr)
    val_probs_map["Random Forest"] = rf.predict_proba(X_va)[:, 1]
    test_probs_map["Random Forest"] = rf.predict_proba(X_te)[:, 1]

    # 2. SVM
    svm = SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=seed)
    svm.fit(X_tr, y_tr)
    val_probs_map["SVM"] = svm.predict_proba(X_va)[:, 1]
    test_probs_map["SVM"] = svm.predict_proba(X_te)[:, 1]

    # 3. XGBoost
    from xgboost import XGBClassifier

    pos_count = max(int(np.sum(y_tr == 1)), 1)
    neg_count = max(int(np.sum(y_tr == 0)), 1)
    xgb = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        scale_pos_weight=neg_count / pos_count,
        eval_metric="logloss", random_state=seed,
    )
    xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    val_probs_map["XGBoost"] = xgb.predict_proba(X_va)[:, 1]
    test_probs_map["XGBoost"] = xgb.predict_proba(X_te)[:, 1]

    # 4. 3D ResNet (with fair train-only CT augmentation + val calibration)
    seed_everything(seed)
    val_probs_map["3D ResNet"], test_probs_map["3D ResNet"] = train_eval_torch_baseline(
        "3D ResNet", ResNet3DClassifier(embed_dim=128, dropout=0.30),
        tr_patches, tr_rad, y_tr, va_patches, va_rad, y_va, te_patches, te_rad,
        model_cfg["training"], device, epochs=args.epochs, batch_size=args.batch_size, use_img_aug=True,
    )

    # 5. 3D CNN + Radiomics (with fair train-only CT augmentation + val calibration)
    seed_everything(seed)
    val_probs_map["3D CNN + Radiomics"], test_probs_map["3D CNN + Radiomics"] = train_eval_torch_baseline(
        "3D CNN + Radiomics", CNN3DRadiomicsFusion(radiomics_dim=rad_dim, cnn_dim=128, rad_dim=64, dropout=0.30),
        tr_patches, tr_rad, y_tr, va_patches, va_rad, y_va, te_patches, te_rad,
        model_cfg["training"], device, epochs=args.epochs, batch_size=args.batch_size, use_img_aug=True,
    )

    # 6. GAT (graph-learning baseline)
    seed_everything(seed)
    val_probs_map["GAT"], test_probs_map["GAT"] = train_eval_torch_baseline(
        "GAT", RadiomicsGATBaseline(radiomics_dim=rad_dim, hidden_dim=64, num_heads=4, k_neighbors=k_neighbors, dropout=0.30),
        tr_patches, tr_rad, y_tr, va_patches, va_rad, y_va, te_patches, te_rad,
        model_cfg["training"], device, epochs=args.epochs, batch_size=args.batch_size, use_img_aug=False,
    )

    # 7. RGGA-Net-inspired baseline (with fair train-only CT augmentation + val calibration)
    seed_everything(seed)
    val_probs_map["RGGA-Net-inspired baseline"], test_probs_map["RGGA-Net-inspired baseline"] = train_eval_torch_baseline(
        "RGGA-Net-inspired baseline",
        RGGANetBaseline(radiomics_dim=rad_dim, d_model=128, hidden_dim=64, num_heads=4, k_neighbors=k_neighbors, dropout=0.30),
        tr_patches, tr_rad, y_tr, va_patches, va_rad, y_va, te_patches, te_rad,
        model_cfg["training"], device, epochs=args.epochs, batch_size=args.batch_size, use_img_aug=True,
    )

    # 8. Proposed PulmoGraph-X (with Inductive Training Reference Bank)
    proposed_ckpt = ckpt_dir / "pulmograph_x_hybrid_gat.pt"
    if args.retrain_proposed or not proposed_ckpt.exists():
        train_and_evaluate_mode(
            ds_cfg, model_cfg, mode="hybrid_gat", epochs_override=args.epochs, batch_size=args.batch_size
        )

    ckpt = torch.load(proposed_ckpt, map_location=device, weights_only=False)
    proposed = PulmoGraphX(ckpt["model_cfg"], radiomics_dim=int(ckpt["radiomics_dim"]), mode="hybrid_gat").to(device)
    proposed.load_state_dict(ckpt["model_state_dict"])
    proposed.eval()

    # Attach frozen training reference bank for deterministic, batch-independent inductive inference
    proposed.fit_reference_bank(tr_patches, tr_rad, device=device)

    # Verify inductive invariance: single-nodule prediction == full-batch prediction
    with torch.no_grad():
        batch_logits = proposed(te_patches.to(device), te_rad.to(device), return_details=False)["logits"].cpu()
        single_logits = proposed(te_patches[:1].to(device), te_rad[:1].to(device), return_details=False)["logits"].cpu()
        max_diff = float(torch.max(torch.abs(batch_logits[:1] - single_logits)).item())
    print(f"\n[Inductive Invariance Check] Single-nodule vs Batch max logit diff = {max_diff:.2e} (PASS={max_diff < 1e-4})")

    va_logits = predict_logits_4view_tta(proposed, va_patches, va_rad, va_coords, device)
    te_logits = predict_logits_4view_tta(proposed, te_patches, te_rad, te_coords, device)
    temp_prop = fit_temperature(va_logits, y_va)
    val_probs_map["Proposed PulmoGraph-X"] = torch.softmax(va_logits / temp_prop, dim=-1)[:, 1].numpy()
    test_probs_map["Proposed PulmoGraph-X"] = torch.softmax(te_logits / temp_prop, dim=-1)[:, 1].numpy()

    # Fair uniform threshold tuning on validation split for ALL 8 models
    thresholds: Dict[str, float] = {}
    preds_map: Dict[str, np.ndarray] = {}
    for name in purposes:
        if args.thresh_mode == "fixed":
            t_star = 0.50
        else:
            t_star, _ = tune_validation_threshold(y_va, val_probs_map[name], criterion=args.thresh_mode)
        thresholds[name] = t_star
        preds_map[name] = (test_probs_map[name] >= t_star).astype(int)

    prop_preds = preds_map["Proposed PulmoGraph-X"]

    rows = []
    ci_rows = []
    for name, probs in test_probs_map.items():
        t_star = thresholds[name]
        m = compute_classification_metrics(y_te, probs, threshold=t_star)
        cis = bootstrap_metric_cis(y_te, probs, threshold=t_star, n_boot=1000, seed=seed)
        p_mcnemar = 1.0 if name == "Proposed PulmoGraph-X" else mcnemar_exact_pvalue(y_te, prop_preds, preds_map[name])

        rows.append(
            {
                "Model": name,
                "Purpose": purposes[name],
                "Val_Thresh": t_star,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall / Sensitivity": m["sensitivity"],
                "Specificity": m["specificity"],
                "F1-score": m["f1"],
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "Brier": m["brier"],
                "ECE": m["ece"],
                "CM (TN/FP/FN/TP)": f"{m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}",
                "McNemar_p": p_mcnemar,
            }
        )
        ci_rows.append(
            {
                "Model": name,
                "Accuracy (95% CI)": f"{m['accuracy']:.3f} [{cis['accuracy'][0]:.3f}, {cis['accuracy'][1]:.3f}]",
                "Precision (95% CI)": f"{m['precision']:.3f} [{cis['precision'][0]:.3f}, {cis['precision'][1]:.3f}]",
                "F1 (95% CI)": f"{m['f1']:.3f} [{cis['f1'][0]:.3f}, {cis['f1'][1]:.3f}]",
                "ROC-AUC (95% CI)": f"{m['roc_auc']:.3f} [{cis['roc_auc'][0]:.3f}, {cis['roc_auc'][1]:.3f}]",
                "PR-AUC (95% CI)": f"{m['pr_auc']:.3f} [{cis['pr_auc'][0]:.3f}, {cis['pr_auc'][1]:.3f}]",
            }
        )

    table1_df = pd.DataFrame(rows)
    ci_df = pd.DataFrame(ci_rows)

    csv_path = metrics_dir / "table1_comparative_performance.csv"
    ci_path = metrics_dir / "table1_bootstrap_cis.csv"
    md_path = metrics_dir / "table1_comparative_performance.md"
    plot_path = metrics_dir / "table1_comparative_roc_pr.png"

    table1_df.to_csv(csv_path, index=False)
    ci_df.to_csv(ci_path, index=False)
    try:
        md_text = table1_df.to_markdown(index=False, floatfmt=".4f")
    except ImportError:
        md_text = table1_df.to_string(index=False, float_format=lambda x: f"{x:.4f}")
    md_path.write_text(md_text, encoding="utf-8")
    plot_roc_and_pr_curves(y_te, test_probs_map, plot_path)

    print(f"\n================ TABLE 1: FAIR COMPARATIVE BENCHMARK (thresh_mode={args.thresh_mode}) ================")
    print(table1_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n================ TABLE 1B: 95% STRATIFIED BOOTSTRAP CONFIDENCE INTERVALS ================")
    print(ci_df.to_string(index=False))
    print(f"\nSaved -> {csv_path}, {ci_path}, {plot_path}")


if __name__ == "__main__":
    main()