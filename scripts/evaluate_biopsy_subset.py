import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.pulmograph_x import PulmoGraphX
from src.training.train import load_split_tensors
from src.utils.calibration import predict_logits_4view_tta
from src.utils.metrics import bootstrap_metric_cis, compute_classification_metrics
from src.utils.seed import get_device


def load_tcia_biopsy_labels(xls_path: Path) -> pd.DataFrame:
    """
    Parse TCIA LIDC-IDRI patient-level diagnosis file:
      1 -> Benign (0)
      2 -> Malignant, primary lung cancer (1)
      3 -> Malignant, metastatic (1)
      0 / NaN -> Unknown (excluded)
    """
    if not xls_path.exists():
        raise FileNotFoundError(f"TCIA biopsy file not found: {xls_path}")

    df = pd.read_excel(xls_path)
    cols_lower = {c: str(c).lower().replace("\n", " ") for c in df.columns}

    id_col = next(
        (c for c, cl in cols_lower.items() if "patient" in cl or "tcia" in cl),
        df.columns[0],
    )
    diag_col = next(
        (c for c, cl in cols_lower.items() if "diagnosis" in cl and "method" not in cl),
        df.columns[1],
    )
    method_col: Optional[str] = next(
        (c for c, cl in cols_lower.items() if "method" in cl),
        None,
    )

    out = pd.DataFrame()
    out["patient_id"] = df[id_col].astype(str).str.strip()
    out["raw_diagnosis_code"] = pd.to_numeric(df[diag_col], errors="coerce")
    if method_col is not None:
        out["diagnosis_method_code"] = pd.to_numeric(df[method_col], errors="coerce")

    out = out[out["raw_diagnosis_code"].isin([1, 2, 3])].copy()
    out["biopsy_label"] = (out["raw_diagnosis_code"].isin([2, 3])).astype(int)
    out = out.drop_duplicates(subset=["patient_id"]).reset_index(drop=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PulmoGraph-X on TCIA biopsy-confirmed patients.")
    parser.add_argument("--dataset-config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_gat.yaml")
    parser.add_argument(
        "--biopsy-xls",
        type=str,
        default="data/raw/medotter_lidc/aux/tcia-diagnosis-data-2012-04-20.xls",
    )
    parser.add_argument("--mode", type=str, default="hybrid_gat")
    args = parser.parse_args()

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    device = get_device(str(model_cfg["experiment"].get("device", "auto")))
    processed_dir = Path(ds_cfg["dataset"]["processed_dir"])
    radiomics_csv = Path(ds_cfg["dataset"]["radiomics_dir"]) / "radiomics_selected.csv"
    ckpt_path = Path(model_cfg["experiment"]["checkpoint_dir"]) / f"pulmograph_x_{args.mode}.pt"
    metrics_dir = Path(model_cfg["experiment"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run `python scripts/run_training.py` first.")

    biopsy_df = load_tcia_biopsy_labels(Path(args.biopsy_xls))
    print(
        f"[Biopsy] Loaded {len(biopsy_df)} pathology-labeled TCIA patients "
        f"(Benign={(biopsy_df['biopsy_label']==0).sum()}, Malignant={(biopsy_df['biopsy_label']==1).sum()})."
    )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PulmoGraphX(ckpt["model_cfg"], radiomics_dim=int(ckpt["radiomics_dim"]), mode=args.mode).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if ckpt.get("reference_bank") is not None:
        model.set_reference_bank(ckpt["reference_bank"])
    elif args.mode in ("hybrid_gat", "cnn_gat"):
        _, tr_p, tr_r, _, _ = load_split_tensors(processed_dir, radiomics_csv, "train")
        model.fit_reference_bank(tr_p, tr_r, device=device)

    temperature = float(ckpt.get("temperature", 1.0))
    threshold = float(ckpt.get("best_threshold", 0.50))

    # Score held-out test split and combined unseen (val + test) split separately
    split_frames = []
    for split_name in ("val", "test"):
        df_s, p_s, r_s, c_s, _ = load_split_tensors(processed_dir, radiomics_csv, split_name)
        logits = predict_logits_4view_tta(model, p_s, r_s, c_s, device)
        probs = torch.softmax(logits / temperature, dim=-1)[:, 1].numpy()
        df_s = df_s.copy()
        df_s["split"] = split_name
        df_s["prob_malignant"] = probs
        split_frames.append(df_s)

    unseen_df = pd.concat(split_frames, ignore_index=True)

    summary_rows = []
    for cohort_name, subset_df in [
        ("Held-out Test Split (Unseen)", unseen_df[unseen_df["split"] == "test"]),
        ("All Unseen Splits (Val + Test)", unseen_df),
    ]:
        # Patient-level max-risk pooling (clinical standard: patient risk = highest-risk nodule)
        pat_agg = (
            subset_df.groupby("patient_id", as_index=False)
            .agg(
                patient_prob=("prob_malignant", "max"),
                n_nodules=("nodule_id", "count"),
                max_lidc_rating=("malignancy_rating", "max") if "malignancy_rating" in subset_df.columns else ("label", "max"),
            )
            .merge(biopsy_df, on="patient_id", how="inner")
        )

        if pat_agg.empty:
            print(f"[Biopsy] {cohort_name}: 0 overlapping biopsy-confirmed patients in current subset.")
            continue

        y_true = pat_agg["biopsy_label"].to_numpy(dtype=np.int64)
        y_prob = pat_agg["patient_prob"].to_numpy(dtype=np.float64)
        m = compute_classification_metrics(y_true, y_prob, threshold=threshold)
        cis = bootstrap_metric_cis(y_true, y_prob, threshold=threshold, n_boot=1000, seed=42)

        summary_rows.append(
            {
                "Cohort": cohort_name,
                "Patients": len(pat_agg),
                "Benign/Mal": f"{int((y_true==0).sum())}/{int((y_true==1).sum())}",
                "Threshold": threshold,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["sensitivity"],
                "Specificity": m["specificity"],
                "F1-score": m["f1"],
                "ROC-AUC": m["roc_auc"],
                "ROC-AUC 95% CI": f"[{cis['roc_auc'][0]:.3f}, {cis['roc_auc'][1]:.3f}]",
                "Brier": m["brier"],
                "CM (TN/FP/FN/TP)": f"{m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}",
            }
        )

        if cohort_name.startswith("All Unseen"):
            pat_agg["pred_label"] = (pat_agg["patient_prob"] >= threshold).astype(int)
            pat_agg.to_csv(metrics_dir / "biopsy_patient_predictions.csv", index=False)

    if summary_rows:
        out_df = pd.DataFrame(summary_rows)
        out_path = metrics_dir / "biopsy_pathology_validation.csv"
        out_df.to_csv(out_path, index=False)
        print("\n================ TCIA BIOPSY / PATHOLOGY VALIDATION ================")
        print(out_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"\nSaved -> {out_path}")
    else:
        print(
            "[Biopsy] No overlap found in current val/test splits. "
            "Expanding beyond 140 scans (or running full LIDC-IDRI) will include ~60–100 biopsy-confirmed patients."
        )


if __name__ == "__main__":
    main()