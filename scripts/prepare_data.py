import argparse
import sys
from pathlib import Path
import yaml

# Allow running directly as `python scripts/prepare_data.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ct_loader import generate_synthetic_dataset, prepare_lidc_dataset
from src.datasets.splits import create_patient_grouped_splits, save_splits
from src.utils.perturbations import split_borderline_cohorts
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CT patches and zero-leakage patient-grouped splits.")
    parser.add_argument("--config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--mode", type=str, default=None, choices=["synthetic", "lidc"])
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(int(cfg["splits"]["seed"]))
    mode = args.mode or cfg["dataset"]["mode"]

    if mode == "synthetic":
        print("[prepare_data] Generating synthetic LIDC-style CT patches & masks...")
        metadata_df = generate_synthetic_dataset(cfg)
    else:
        print("[prepare_data] Preprocessing real LIDC/LUNA16 CT scans...")
        metadata_df = prepare_lidc_dataset(cfg)

    split_cfg = cfg["splits"]
    train_df, val_df, test_df = create_patient_grouped_splits(
        metadata_df,
        patient_col=split_cfg["patient_id_col"],
        label_col=split_cfg["label_col"],
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        seed=int(split_cfg["seed"]),
    )

    processed_dir = Path(cfg["dataset"]["processed_dir"])
    save_splits(train_df, val_df, test_df, processed_dir)

    cohorts = split_borderline_cohorts(
        metadata_df,
        rating_col=split_cfg["rating_col"],
        low=float(split_cfg["borderline_low"]),
        high=float(split_cfg["borderline_high"]),
    )

    print(
        f"[prepare_data] Done! Total nodules={len(metadata_df)} | "
        f"Train={len(train_df)} ({train_df['patient_id'].nunique()} patients) | "
        f"Val={len(val_df)} ({val_df['patient_id'].nunique()} patients) | "
        f"Test={len(test_df)} ({test_df['patient_id'].nunique()} patients)"
    )
    print(
        f"[prepare_data] Cohorts -> Clear Benign={len(cohorts['clear_benign'])}, "
        f"Borderline (~3)={len(cohorts['borderline'])}, "
        f"Clear Malignant={len(cohorts['clear_malignant'])}"
    )


if __name__ == "__main__":
    main()