import argparse
import copy
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ct_loader import load_patch_and_mask
from src.explainability.uncertainty import estimate_mc_dropout_uncertainty
from src.models.baselines import RGGANetBaseline
from src.models.pulmograph_x import PulmoGraphX, coral_ordinal_loss
from src.radiomics.extractor import RadiomicsExtractor
from src.radiomics.selector import RadiomicsFeatureSelector
from src.training.losses import build_loss_fn
from src.utils.calibration import (
    augment_ct_batch,
    fit_temperature,
    predict_logits_4view_tta,
    tune_validation_threshold,
)
from src.utils.disagreement import enrich_with_annotator_disagreement
from src.utils.metrics import (
    bootstrap_metric_cis,
    compute_classification_metrics,
    mcnemar_exact_pvalue,
)
from src.utils.seed import get_device, seed_everything

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_or_extract_raw_radiomics(
    meta_df: pd.DataFrame,
    processed_dir: Path,
    radiomics_dir: Path,
    rad_cfg: Dict,
) -> pd.DataFrame:
    """Reuse cached raw PyRadiomics table if aligned with metadata.csv; otherwise extract once."""
    meta_ids = set(meta_df["nodule_id"].astype(str))
    for candidate in ("radiomics_raw.csv", "radiomics_features_raw.csv"):
        p = radiomics_dir / candidate
        if p.exists():
            df = pd.read_csv(p)
            if "nodule_id" in df.columns and meta_ids.issubset(set(df["nodule_id"].astype(str))):
                print(f"[CV] Loaded cached raw radiomics from {p} ({len(df)} rows).", flush=True)
                return df

    print("[CV] Extracting raw radiomics features once across cohort...", flush=True)
    extractor = RadiomicsExtractor(rad_cfg)
    raw_df = extractor.extract_dataset(meta_df, processed_dir, show_progress=True)
    radiomics_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(radiomics_dir / "radiomics_raw.csv", index=False)
    return raw_df


def train_pulmograph_fold(
    mode: str,
    model_cfg: Dict,
    tr_patches: torch.Tensor,
    tr_rad: torch.Tensor,
    tr_y: np.ndarray,
    tr_ord: np.ndarray,
    tr_agr: np.ndarray,
    va_patches: torch.Tensor,
    va_rad: torch.Tensor,
    va_y: np.ndarray,
    te_patches: torch.Tensor,
    te_rad: torch.Tensor,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    export_extras: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Train one PulmoGraph-X ablation mode on a single CV fold with joint ordinal loss & inductive bank."""
    seed_everything(seed)
    cfg = copy.deepcopy(model_cfg)
    cfg["model"]["mode"] = mode
    train_cfg = cfg["training"]

    model = PulmoGraphX(cfg, radiomics_dim=int(tr_rad.shape[1]), mode=mode).to(device)
    model.clear_reference_bank()
    criterion = build_loss_fn(train_cfg, tr_y, device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(train_cfg.get("lr", 5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-3)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    tr_labels = torch.tensor(tr_y, dtype=torch.long)
    tr_ord_t = torch.tensor(tr_ord, dtype=torch.long)
    tr_agr_t = torch.tensor(tr_agr, dtype=torch.float32)
    va_labels = torch.tensor(va_y, dtype=torch.long)

    eff_batch = min(batch_size, len(tr_y))
    drop_last = (len(tr_y) > eff_batch) and (len(tr_y) % eff_batch == 1)
    loader = DataLoader(
        TensorDataset(tr_patches, tr_rad, tr_labels, tr_ord_t, tr_agr_t),
        batch_size=eff_batch,
        shuffle=True,
        drop_last=drop_last,
    )

    use_img_aug = mode in ("cnn_only", "cnn_radiomics", "cnn_gat", "hybrid_gat")
    best_score = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _ in range(1, epochs + 1):
        model.train()
        for b_p, b_r, b_y, b_o, b_a in loader:
            b_p, b_r, b_y = b_p.to(device), b_r.to(device), b_y.to(device)
            b_o, b_a = b_o.to(device), b_a.to(device)
            if use_img_aug:
                b_p = augment_ct_batch(b_p)
            optimizer.zero_grad()
            out = model(b_p, b_r, return_details=False, node_agreement=b_a)
            loss = criterion(out["logits"], b_y) + 0.35 * coral_ordinal_loss(
                out["ordinal_cum_logits"], b_o
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(va_patches.to(device), va_rad.to(device), return_details=False)["logits"]
            va_loss = float(criterion(va_logits, va_labels.to(device)).item())
            va_probs = torch.softmax(va_logits, dim=-1)[:, 1].cpu().numpy()

        va_m = compute_classification_metrics(va_y, va_probs)
        score = va_m["roc_auc"] if np.isfinite(va_m["roc_auc"]) else va_m["f1"]

        improved = (score > best_score + 1e-4) or (
            abs(score - best_score) <= 1e-4 and va_loss < best_val_loss - 1e-4
        )
        if improved:
            best_score = float(score)
            best_val_loss = float(va_loss)
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    if mode in ("hybrid_gat", "cnn_gat"):
        model.fit_reference_bank(tr_patches, tr_rad, device=device, train_agreement=tr_agr_t)

    va_logits = predict_logits_4view_tta(model, va_patches, va_rad, None, device)
    te_logits = predict_logits_4view_tta(model, te_patches, te_rad, None, device)
    temp = fit_temperature(va_logits, va_y)
    va_cal = torch.softmax(va_logits / temp, dim=-1)[:, 1].numpy()
    te_cal = torch.softmax(te_logits / temp, dim=-1)[:, 1].numpy()

    extras: Dict = {}
    if export_extras:
        te_raw = torch.softmax(te_logits, dim=-1)[:, 1].numpy()
        with torch.no_grad():
            te_det = model(te_patches.to(device), te_rad.to(device), return_details=False)
            ord_p = te_det["ordinal_probs"].cpu().numpy()
            exp_r = te_det["expected_rating"].cpu().numpy()
        mc = estimate_mc_dropout_uncertainty(
            model=model,
            patches=te_patches,
            radiomics=te_rad,
            coords=None,
            device=device,
            mc_passes=20,
            entropy_threshold=float(cfg["uncertainty"].get("entropy_threshold", 0.75)),
            temperature=temp,
            decision_threshold=0.50,
        )
        extras = {
            "raw_probs": te_raw,
            "temperature": temp,
            "ordinal_probs": ord_p,
            "expected_rating": exp_r,
            "predictive_entropy": mc["predictive_entropy"],
            "aleatoric_entropy": mc["aleatoric_entropy"],
            "epistemic_mi": mc["epistemic_mi"],
            "mc_std": mc["std_probs"],
        }

    return va_cal, te_cal, extras


def train_rgganet_fold(
    model_cfg: Dict,
    tr_patches: torch.Tensor,
    tr_rad: torch.Tensor,
    tr_y: np.ndarray,
    va_patches: torch.Tensor,
    va_rad: torch.Tensor,
    va_y: np.ndarray,
    te_patches: torch.Tensor,
    te_rad: torch.Tensor,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train RGGA-Net-inspired baseline cleanly on one CV fold with matching augmentation & calibration."""
    seed_everything(seed)
    train_cfg = model_cfg["training"]
    k_neighbors = int(model_cfg["graph"].get("k_neighbors", 4))
    model = RGGANetBaseline(
        radiomics_dim=int(tr_rad.shape[1]),
        d_model=128,
        hidden_dim=64,
        num_heads=4,
        k_neighbors=k_neighbors,
        dropout=0.30,
    ).to(device)
    criterion = build_loss_fn(train_cfg, tr_y, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-3)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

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

    for _ in range(1, epochs + 1):
        model.train()
        for b_p, b_r, b_y in loader:
            b_p, b_r, b_y = augment_ct_batch(b_p.to(device)), b_r.to(device), b_y.to(device)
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
            best_score = float(score)
            best_val_loss = float(va_loss)
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_logits = model(va_patches.to(device), va_rad.to(device)).cpu()
        te_logits = model(te_patches.to(device), te_rad.to(device)).cpu()

    temp = fit_temperature(va_logits, va_y)
    return (
        torch.softmax(va_logits / temp, dim=-1)[:, 1].numpy(),
        torch.softmax(te_logits / temp, dim=-1)[:, 1].numpy(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Leakage-free 5-fold patient-grouped CV across 5 controlled ablations & key baselines."
    )
    parser.add_argument("--dataset-config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--radiomics-config", type=str, default="configs/radiomics.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_gat.yaml")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--thresh-mode", type=str, default="fixed", choices=("fixed", "f1", "youden"))
    parser.add_argument("--resume", action="store_true", help="Resume from last completed CV fold.")
    args = parser.parse_args()

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(args.radiomics_config, "r", encoding="utf-8") as f:
        rad_cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    seed = int(model_cfg["experiment"].get("seed", 42))
    seed_everything(seed)
    device = get_device(str(model_cfg["experiment"].get("device", "auto")))

    processed_dir = Path(ds_cfg["dataset"]["processed_dir"])
    radiomics_dir = Path(ds_cfg["dataset"]["radiomics_dir"])
    metrics_dir = Path(model_cfg["experiment"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = metrics_dir / "cv5_resume_state.joblib"

    meta_df = pd.read_csv(processed_dir / "metadata.csv").reset_index(drop=True)
    meta_df["nodule_id"] = meta_df["nodule_id"].astype(str)
    meta_df["patient_id"] = meta_df["patient_id"].astype(str)
    meta_df = enrich_with_annotator_disagreement(meta_df)

    raw_rad_df = load_or_extract_raw_radiomics(meta_df, processed_dir, radiomics_dir, rad_cfg)
    raw_rad_df["nodule_id"] = raw_rad_df["nodule_id"].astype(str)
    raw_feat_cols = [c for c in raw_rad_df.columns if c not in ("nodule_id", "patient_id", "split", "label")]

    merged = meta_df.merge(raw_rad_df[["nodule_id"] + raw_feat_cols], on="nodule_id", how="inner").reset_index(drop=True)
    all_patches = torch.tensor(
        np.stack([load_patch_and_mask(processed_dir, p)[0] for p in merged["patch_path"]], axis=0),
        dtype=torch.float32,
    )
    y_all = merged["label"].to_numpy(dtype=np.int64)
    ord_all = merged["ordinal_label"].to_numpy(dtype=np.int64)
    agr_all = merged["agreement_weight"].to_numpy(dtype=np.float32)
    groups = merged["patient_id"].to_numpy()
    n_total = len(merged)

    model_names = [
        "Ablation: radiomics_only",
        "Ablation: cnn_only",
        "Ablation: cnn_radiomics",
        "Ablation: cnn_gat",
        "Proposed PulmoGraph-X (hybrid_gat)",
        "Baseline: Random Forest",
        "Baseline: SVM",
        "Baseline: XGBoost",
        "Baseline: RGGA-Net-inspired",
    ]

    def init_extra_arrays():
        return {
            "raw_probs": np.zeros(n_total, dtype=np.float64),
            "ordinal_probs": np.zeros((n_total, 5), dtype=np.float64),
            "expected_rating": np.zeros(n_total, dtype=np.float64),
            "predictive_entropy": np.zeros(n_total, dtype=np.float64),
            "aleatoric_entropy": np.zeros(n_total, dtype=np.float64),
            "epistemic_mi": np.zeros(n_total, dtype=np.float64),
            "mc_std": np.zeros(n_total, dtype=np.float64),
            "fold_id": np.zeros(n_total, dtype=np.int64),
        }

    if args.resume and ckpt_file.exists():
        state = joblib.load(ckpt_file)
        if state.get("version") == 2 and state.get("n_total") == n_total and state.get("folds") == args.folds:
            completed_folds = set(state["completed_folds"])
            oof_probs = state["oof_probs"]
            oof_preds = state["oof_preds"]
            oof_pgx_extra = state["oof_pgx_extra"]
            fold_records = state["fold_records"]
            print(f"[CV] RESUMING: {len(completed_folds)}/{args.folds} folds already saved.", flush=True)
        else:
            completed_folds = set()
            oof_probs = {m: np.zeros(n_total, dtype=np.float64) for m in model_names}
            oof_preds = {m: np.zeros(n_total, dtype=np.int64) for m in model_names}
            oof_pgx_extra = init_extra_arrays()
            fold_records = []
    else:
        completed_folds = set()
        oof_probs = {m: np.zeros(n_total, dtype=np.float64) for m in model_names}
        oof_preds = {m: np.zeros(n_total, dtype=np.int64) for m in model_names}
        oof_pgx_extra = init_extra_arrays()
        fold_records = []

    outer_cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=seed)
    print(
        f"\n[CV] Starting {args.folds}-Fold Patient-Grouped CV on {n_total} nodules "
        f"({merged['patient_id'].nunique()} patients, epochs={args.epochs}, patience={args.patience}, device={device})...",
        flush=True,
    )

    try:
        for fold_idx, (dev_idx, test_idx) in enumerate(outer_cv.split(np.zeros(n_total), y_all, groups)):
            if fold_idx in completed_folds:
                print(f"\n--- Fold {fold_idx + 1}/{args.folds} already completed (skipping) ---", flush=True)
                continue

            fold_t0 = time.time()
            inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + fold_idx)
            in_tr_rel, in_va_rel = next(inner_cv.split(np.zeros(len(dev_idx)), y_all[dev_idx], groups[dev_idx]))
            train_idx = dev_idx[in_tr_rel]
            val_idx = dev_idx[in_va_rel]

            p_tr, p_va, p_te = set(groups[train_idx]), set(groups[val_idx]), set(groups[test_idx])
            assert p_tr.isdisjoint(p_va) and p_tr.isdisjoint(p_te) and p_va.isdisjoint(p_te), "Patient leakage detected!"

            selector = RadiomicsFeatureSelector(rad_cfg)
            X_tr_np = selector.fit_transform(merged.iloc[train_idx][raw_feat_cols], y_all[train_idx]).to_numpy(dtype=np.float32)
            X_va_np = selector.transform(merged.iloc[val_idx][raw_feat_cols]).to_numpy(dtype=np.float32)
            X_te_np = selector.transform(merged.iloc[test_idx][raw_feat_cols]).to_numpy(dtype=np.float32)

            tr_rad, va_rad, te_rad = torch.tensor(X_tr_np), torch.tensor(X_va_np), torch.tensor(X_te_np)
            tr_p, va_p, te_p = all_patches[train_idx], all_patches[val_idx], all_patches[test_idx]
            y_tr, y_va, y_te = y_all[train_idx], y_all[val_idx], y_all[test_idx]
            o_tr, a_tr = ord_all[train_idx], agr_all[train_idx]

            print(
                f"\n--- Fold {fold_idx + 1}/{args.folds} | "
                f"Train={len(train_idx)} ({len(p_tr)} pts) | Val={len(val_idx)} ({len(p_va)} pts) | "
                f"Test={len(test_idx)} ({len(p_te)} pts) | Selected rad={X_tr_np.shape[1]} ---",
                flush=True,
            )

            def record_model(name: str, vp: np.ndarray, tp: np.ndarray, dt: float) -> None:
                t_star = (
                    0.50
                    if args.thresh_mode == "fixed"
                    else tune_validation_threshold(y_va, vp, criterion=args.thresh_mode)[0]
                )
                preds = (tp >= t_star).astype(int)
                oof_probs[name][test_idx] = tp
                oof_preds[name][test_idx] = preds
                m = compute_classification_metrics(y_te, tp, threshold=t_star)
                fold_records.append({"fold": fold_idx + 1, "Model": name, "thresh": t_star, **m})
                print(
                    f"  {name:35s} | Acc={m['accuracy']:.3f} Prec={m['precision']:.3f} "
                    f"Rec={m['sensitivity']:.3f} F1={m['f1']:.3f} AUC={m['roc_auc']:.3f} "
                    f"PR={m['pr_auc']:.3f} ({dt:.1f}s)",
                    flush=True,
                )

            ablation_map = [
                ("radiomics_only", "Ablation: radiomics_only"),
                ("cnn_only", "Ablation: cnn_only"),
                ("cnn_radiomics", "Ablation: cnn_radiomics"),
                ("cnn_gat", "Ablation: cnn_gat"),
                ("hybrid_gat", "Proposed PulmoGraph-X (hybrid_gat)"),
            ]
            for mode_key, label_name in ablation_map:
                t0 = time.time()
                vp, tp, ex = train_pulmograph_fold(
                    mode_key, model_cfg, tr_p, tr_rad, y_tr, o_tr, a_tr,
                    va_p, va_rad, y_va, te_p, te_rad,
                    device=device, epochs=args.epochs, patience=args.patience,
                    batch_size=args.batch_size, seed=seed + fold_idx,
                    export_extras=(mode_key == "hybrid_gat"),
                )
                record_model(label_name, vp, tp, time.time() - t0)
                if mode_key == "hybrid_gat" and ex:
                    oof_pgx_extra["raw_probs"][test_idx] = ex["raw_probs"]
                    oof_pgx_extra["ordinal_probs"][test_idx] = ex["ordinal_probs"]
                    oof_pgx_extra["expected_rating"][test_idx] = ex["expected_rating"]
                    oof_pgx_extra["predictive_entropy"][test_idx] = ex["predictive_entropy"]
                    oof_pgx_extra["aleatoric_entropy"][test_idx] = ex["aleatoric_entropy"]
                    oof_pgx_extra["epistemic_mi"][test_idx] = ex["epistemic_mi"]
                    oof_pgx_extra["mc_std"][test_idx] = ex["mc_std"]
                    oof_pgx_extra["fold_id"][test_idx] = fold_idx + 1

            # External Baselines
            t0 = time.time()
            rf = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=seed + fold_idx)
            rf.fit(X_tr_np, y_tr)
            record_model("Baseline: Random Forest", rf.predict_proba(X_va_np)[:, 1], rf.predict_proba(X_te_np)[:, 1], time.time() - t0)

            t0 = time.time()
            svm = CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=seed + fold_idx),
                cv=3,
                ensemble=False,
            )
            svm.fit(X_tr_np, y_tr)
            record_model("Baseline: SVM", svm.predict_proba(X_va_np)[:, 1], svm.predict_proba(X_te_np)[:, 1], time.time() - t0)

            t0 = time.time()
            from xgboost import XGBClassifier

            pos_c, neg_c = max(int(np.sum(y_tr == 1)), 1), max(int(np.sum(y_tr == 0)), 1)
            xgb = XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
                scale_pos_weight=neg_c / pos_c, eval_metric="logloss", random_state=seed + fold_idx,
            )
            xgb.fit(X_tr_np, y_tr, eval_set=[(X_va_np, y_va)], verbose=False)
            record_model("Baseline: XGBoost", xgb.predict_proba(X_va_np)[:, 1], xgb.predict_proba(X_te_np)[:, 1], time.time() - t0)

            t0 = time.time()
            vp_rgga, tp_rgga = train_rgganet_fold(
                model_cfg, tr_p, tr_rad, y_tr, va_p, va_rad, y_va, te_p, te_rad,
                device=device, epochs=args.epochs, patience=args.patience,
                batch_size=args.batch_size, seed=seed + fold_idx,
            )
            record_model("Baseline: RGGA-Net-inspired", vp_rgga, tp_rgga, time.time() - t0)

            completed_folds.add(fold_idx)
            joblib.dump(
                {
                    "version": 2,
                    "n_total": n_total,
                    "folds": args.folds,
                    "completed_folds": sorted(completed_folds),
                    "oof_probs": oof_probs,
                    "oof_preds": oof_preds,
                    "oof_pgx_extra": oof_pgx_extra,
                    "fold_records": fold_records,
                },
                ckpt_file,
            )
            print(f"[CV] Fold {fold_idx + 1}/{args.folds} saved in {time.time() - fold_t0:.1f}s.", flush=True)

    except KeyboardInterrupt:
        print(
            f"\n[CV] PAUSED cleanly with {len(completed_folds)}/{args.folds} folds saved. "
            "Re-run with `--resume` to continue from the next fold.",
            flush=True,
        )
        return

    fold_df = pd.DataFrame(fold_records)
    fold_df.to_csv(metrics_dir / "cv5_fold_details.csv", index=False)

    # Export full 5-fold OOF PulmoGraph-X predictions (binary + ordinal + disagreement + uncertainty)
    prop_name = "Proposed PulmoGraph-X (hybrid_gat)"
    oof_out = merged[
        [
            c
            for c in (
                "nodule_id", "patient_id", "case_id", "label", "malignancy_rating",
                "ordinal_label", "annotator_std", "annotator_range", "agreement_weight",
                "mask_iou", "is_subsolid", "num_annotators",
            )
            if c in merged.columns
        ]
    ].copy()
    oof_out["fold"] = oof_pgx_extra["fold_id"]
    oof_out["raw_prob_malignant"] = oof_pgx_extra["raw_probs"]
    oof_out["prob_malignant"] = oof_probs[prop_name]
    oof_out["pred_label"] = oof_preds[prop_name]
    for k in range(5):
        oof_out[f"ordinal_p{k + 1}"] = oof_pgx_extra["ordinal_probs"][:, k]
    oof_out["ordinal_pred_class"] = np.argmax(oof_pgx_extra["ordinal_probs"], axis=1)
    oof_out["expected_rating"] = oof_pgx_extra["expected_rating"]
    oof_out["predictive_entropy"] = oof_pgx_extra["predictive_entropy"]
    oof_out["aleatoric_entropy"] = oof_pgx_extra["aleatoric_entropy"]
    oof_out["epistemic_mi"] = oof_pgx_extra["epistemic_mi"]
    oof_out["mc_std"] = oof_pgx_extra["mc_std"]
    oof_out.to_csv(metrics_dir / "cv5_oof_pulmographx.csv", index=False)

    prop_oof_preds = oof_preds[prop_name]
    summary_rows = []
    for name in model_names:
        sub = fold_df[fold_df["Model"] == name]
        oof_m = compute_classification_metrics(y_all, oof_probs[name], threshold=0.50)
        cis = bootstrap_metric_cis(y_all, oof_probs[name], threshold=0.50, n_boot=1000, seed=seed)
        p_mc = 1.0 if name == prop_name else mcnemar_exact_pvalue(y_all, prop_oof_preds, oof_preds[name])

        def fmt(col: str) -> str:
            return f"{sub[col].mean():.4f} ± {sub[col].std():.4f}"

        summary_rows.append(
            {
                "Model": name,
                "Acc (5-fold)": fmt("accuracy"),
                "Prec (5-fold)": fmt("precision"),
                "Rec (5-fold)": fmt("sensitivity"),
                "Spec (5-fold)": fmt("specificity"),
                "F1 (5-fold)": fmt("f1"),
                "ROC-AUC (5-fold)": fmt("roc_auc"),
                "PR-AUC (5-fold)": fmt("pr_auc"),
                "Brier (5-fold)": fmt("brier"),
                "ECE (5-fold)": fmt("ece"),
                "OOF ROC-AUC [95% CI]": f"{oof_m['roc_auc']:.3f} [{cis['roc_auc'][0]:.3f}, {cis['roc_auc'][1]:.3f}]",
                "McNemar_p": round(p_mc, 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    out_csv = metrics_dir / "cv5_ablation_and_benchmark_summary.csv"
    summary_df.to_csv(out_csv, index=False)

    if ckpt_file.exists():
        ckpt_file.unlink()

    print(f"\n================ {args.folds}-FOLD PATIENT-GROUPED CV SUMMARY (N={n_total}, thresh={args.thresh_mode}) ================")
    print(summary_df.to_string(index=False))
    print(f"\nSaved -> {out_csv}, {metrics_dir / 'cv5_fold_details.csv'}, {metrics_dir / 'cv5_oof_pulmographx.csv'}")


if __name__ == "__main__":
    main()