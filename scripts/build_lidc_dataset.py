import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.cm
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
import yaml
from scipy.ndimage import center_of_mass
from tqdm import tqdm

# Compatibility shims for pylidc on Python 3.11 + NumPy >= 1.24 + Matplotlib >= 3.8
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "bool"):
    np.bool = bool
if not hasattr(matplotlib.cm, "cmap_d"):
    matplotlib.cm.cmap_d = {}

import pylidc as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ct_loader import apply_hu_window, extract_25d_patch, resample_sitk_volume
from src.datasets.splits import create_patient_grouped_splits, save_splits
from src.utils.perturbations import split_borderline_cohorts
from src.utils.seed import seed_everything


def index_downloaded_ct_series(raw_root: Path) -> Dict[str, Path]:
    """
    Recursively scan raw_root for DICOM CT series folders and map:
        SeriesInstanceUID -> folder Path
    Works regardless of whether data came from tcia-utils, TCIA Data Retriever, or Kaggle.
    """
    uid_to_dir: Dict[str, Path] = {}
    candidate_dirs = set()

    for dcm_path in raw_root.rglob("*.dcm"):
        candidate_dirs.add(dcm_path.parent)

    for folder in tqdm(sorted(candidate_dirs), desc="Indexing DICOM folders"):
        dcm_files = sorted(folder.glob("*.dcm"))
        if len(dcm_files) < 10:
            # Skip single-slice chest X-rays (CR/DX) or scout localizers
            continue
        try:
            ds = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True)
            if getattr(ds, "Modality", "") != "CT":
                continue
            series_uid = str(ds.SeriesInstanceUID)
            if series_uid not in uid_to_dir:
                uid_to_dir[series_uid] = folder
        except Exception:
            continue

    return uid_to_dir


def load_series_with_z_positions(series_dir: Path) -> Tuple[sitk.Image, np.ndarray]:
    """Load a DICOM CT series via SimpleITK and extract per-slice physical Z coordinates (mm)."""
    reader = sitk.ImageSeriesReader()
    dicom_files = list(reader.GetGDCMSeriesFileNames(str(series_dir)))
    if not dicom_files:
        raise FileNotFoundError(f"No readable GDCM DICOM series in {series_dir}")

    reader.SetFileNames(dicom_files)
    sitk_img = reader.Execute()

    z_positions = []
    for fpath in dicom_files:
        ds = pydicom.dcmread(fpath, stop_before_pixels=True)
        z_positions.append(float(ds.ImagePositionPatient[2]))

    return sitk_img, np.asarray(z_positions, dtype=np.float64)


def rasterize_consensus_mask(
    cluster: List,
    vol_shape_zyx: Tuple[int, int, int],
    slice_z_positions: np.ndarray,
    consensus_level: float = 0.5,
) -> np.ndarray:
    """
    Build a 3D binary consensus ROI mask from all radiologists' polygon contours in a cluster.
    A voxel is included when >= consensus_level fraction of radiologists marked it.
    """
    depth, height, width = vol_shape_zyx
    vote_vol = np.zeros((depth, height, width), dtype=np.uint8)
    z_step = float(np.median(np.abs(np.diff(slice_z_positions)))) if len(slice_z_positions) > 1 else 2.5
    z_tol = max(1.5, 0.75 * z_step)

    for ann in cluster:
        ann_mask = np.zeros((depth, height, width), dtype=np.uint8)
        # Draw inclusion contours first, then subtract exclusion cavities
        contours_sorted = sorted(ann.contours, key=lambda c: (not c.inclusion))
        for contour in contours_sorted:
            z_mm = float(contour.image_z_position)
            z_idx = int(np.argmin(np.abs(slice_z_positions - z_mm)))
            if abs(slice_z_positions[z_idx] - z_mm) > z_tol:
                continue

            pts_rc = contour.to_matrix(include_k=False)
            if pts_rc.shape[0] < 3:
                continue
            # OpenCV fillPoly expects (x, y) = (col, row)
            pts_xy = np.round(pts_rc[:, [1, 0]]).astype(np.int32).reshape((-1, 1, 2))
            fill_val = 1 if contour.inclusion else 0
            cv2.fillPoly(ann_mask[z_idx], [pts_xy], color=fill_val)

        vote_vol += ann_mask

    min_votes = max(1, int(np.ceil(len(cluster) * consensus_level)))
    return (vote_vol >= min_votes).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PulmoGraph-X patches, masks & splits from real LIDC-IDRI DICOMs.")
    parser.add_argument("--config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--raw-dir", type=str, default="data/raw/LIDC-IDRI")
    parser.add_argument("--min-annotators", type=int, default=2, help="Minimum radiologists per nodule cluster.")
    parser.add_argument("--consensus", type=float, default=0.5, help="Consensus mask agreement fraction (0.5 = 50%).")
    parser.add_argument("--max-scans", type=int, default=None, help="Optional cap on number of matched CT scans.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    prep = cfg["preprocessing"]
    split_cfg = cfg["splits"]
    seed_everything(int(split_cfg["seed"]))

    raw_dir = Path(args.raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw LIDC-IDRI directory not found: {raw_dir}")

    processed_dir = Path(cfg["dataset"]["processed_dir"])
    patches_dir = processed_dir / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale synthetic .npz files so old patches never mix with real LIDC data
    for old_npz in patches_dir.glob("*.npz"):
        old_npz.unlink()

    uid_to_dir = index_downloaded_ct_series(raw_dir)
    if not uid_to_dir:
        raise RuntimeError(f"No CT DICOM series found under {raw_dir}. Check your download path.")

    print(f"[build_lidc] Found {len(uid_to_dir)} downloaded CT series. Matching with pylidc database...")

    matched_scans = []
    for uid, folder in uid_to_dir.items():
        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == uid).first()
        if scan is not None:
            matched_scans.append((scan, folder))

    if args.max_scans is not None:
        matched_scans = matched_scans[: args.max_scans]

    print(f"[build_lidc] Matched {len(matched_scans)} LIDC-IDRI scans with radiologist annotations.")
    if not matched_scans:
        raise RuntimeError("None of the downloaded DICOM SeriesInstanceUIDs matched pylidc.")

    target_spacing = tuple(float(s) for s in prep["target_spacing"])
    patch_size = tuple(int(p) for p in prep["patch_size"])
    num_slices = int(prep["num_slices"])

    records: List[Dict] = []
    nodule_counter = 0

    for scan, series_dir in tqdm(matched_scans, desc="Extracting real LIDC nodules"):
        try:
            clusters = scan.cluster_annotations(verbose=False)
        except Exception:
            continue

        valid_clusters = [cl for cl in clusters if len(cl) >= args.min_annotators]
        if not valid_clusters:
            continue

        try:
            sitk_img, slice_z = load_series_with_z_positions(series_dir)
            orig_shape_zyx = sitk.GetArrayFromImage(sitk_img).shape
            resampled_img = resample_sitk_volume(sitk_img, target_spacing, is_mask=False)
            vol_hu = sitk.GetArrayFromImage(resampled_img)
            vol_norm = apply_hu_window(
                vol_hu,
                hu_min=float(prep["hu_min"]),
                hu_max=float(prep["hu_max"]),
                out_range=tuple(prep["normalize_range"]),
            )
        except Exception as exc:
            print(f"[build_lidc] Skipping {scan.patient_id}: {exc}")
            continue

        for cluster in valid_clusters:
            mask_orig = rasterize_consensus_mask(
                cluster=cluster,
                vol_shape_zyx=orig_shape_zyx,
                slice_z_positions=slice_z,
                consensus_level=args.consensus,
            )
            if mask_orig.sum() < 9:
                continue

            sitk_mask = sitk.GetImageFromArray(mask_orig)
            sitk_mask.CopyInformation(sitk_img)
            resampled_mask = resample_sitk_volume(sitk_mask, target_spacing, is_mask=True)
            mask_vol = (sitk.GetArrayFromImage(resampled_mask) > 0).astype(np.uint8)

            if mask_vol.sum() < 9:
                continue

            cz, cy, cx = [int(round(c)) for c in center_of_mass(mask_vol)]
            patch = extract_25d_patch(vol_norm, (cz, cy, cx), patch_size=patch_size, num_slices=num_slices)
            mask_2d = extract_25d_patch(mask_vol, (cz, cy, cx), patch_size=patch_size, num_slices=1)[0]
            mask_2d = (mask_2d > 0).astype(np.uint8)

            if mask_2d.sum() < 4:
                continue

            # Consensus clinical attributes across radiologists
            malignancy_rating = float(np.round(np.mean([ann.malignancy for ann in cluster]), 2))
            texture_mean = float(np.mean([ann.texture for ann in cluster]))
            # LIDC texture scale: 1=Non-Solid (GGO), 3=Part-Solid, 5=Solid
            is_subsolid = int(texture_mean <= 3.5)
            label = 1 if malignancy_rating >= 3.0 else 0

            # Physical coordinates (mm) for GAT spatial proximity
            phys_x, phys_y, phys_z = resampled_img.TransformIndexToPhysicalPoint((cx, cy, cz))

            nodule_counter += 1
            nodule_id = f"LIDC-NOD-{nodule_counter:05d}"
            patch_rel_path = Path("patches") / f"{nodule_id}.npz"
            np.savez_compressed(processed_dir / patch_rel_path, patch=patch, mask=mask_2d)

            records.append(
                {
                    "nodule_id": nodule_id,
                    "patient_id": str(scan.patient_id),
                    "label": label,
                    "malignancy_rating": malignancy_rating,
                    "is_subsolid": is_subsolid,
                    "num_annotators": len(cluster),
                    "texture_mean": round(texture_mean, 2),
                    "coord_x": round(float(phys_x), 2),
                    "coord_y": round(float(phys_y), 2),
                    "coord_z": round(float(phys_z), 2),
                    "patch_path": str(patch_rel_path).replace("\\", "/"),
                }
            )

    if len(records) < 20:
        raise RuntimeError(f"Only extracted {len(records)} nodules—download more LIDC-IDRI scans before training.")

    metadata_df = pd.DataFrame(records)
    metadata_df.to_csv(processed_dir / "metadata.csv", index=False)

    # Leakage-free patient-grouped splits
    train_df, val_df, test_df = create_patient_grouped_splits(
        metadata_df,
        patient_col=split_cfg["patient_id_col"],
        label_col=split_cfg["label_col"],
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        seed=int(split_cfg["seed"]),
    )
    save_splits(train_df, val_df, test_df, processed_dir)

    cohorts = split_borderline_cohorts(
        metadata_df,
        rating_col=split_cfg["rating_col"],
        low=float(split_cfg["borderline_low"]),
        high=float(split_cfg["borderline_high"]),
    )

    print(
        f"\n[build_lidc] Done! Real nodules={len(metadata_df)} | "
        f"Train={len(train_df)} ({train_df['patient_id'].nunique()} patients) | "
        f"Val={len(val_df)} ({val_df['patient_id'].nunique()} patients) | "
        f"Test={len(test_df)} ({test_df['patient_id'].nunique()} patients)"
    )
    print(
        f"[build_lidc] Cohorts -> Clear Benign={len(cohorts['clear_benign'])}, "
        f"Borderline (~3)={len(cohorts['borderline'])}, "
        f"Clear Malignant={len(cohorts['clear_malignant'])}, "
        f"Subsolid={int(metadata_df['is_subsolid'].sum())}"
    )


if __name__ == "__main__":
    main()