from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


def apply_hu_window(
    volume: np.ndarray,
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
    out_range: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Clip CT Hounsfield Units (HU) to lung window and normalize to target range."""
    clipped = np.clip(volume.astype(np.float32), hu_min, hu_max)
    norm = (clipped - hu_min) / max(hu_max - hu_min, 1e-6)
    low, high = out_range
    return (norm * (high - low) + low).astype(np.float32)


def resample_sitk_volume(image, target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0), is_mask: bool = False):
    """Resample a SimpleITK 3D image to isotropic voxel spacing (x, y, z order in SITK)."""
    import SimpleITK as sitk

    orig_spacing = np.array(image.GetSpacing(), dtype=np.float64)
    orig_size = np.array(image.GetSize(), dtype=np.int64)
    # Config specifies (z, y, x); SimpleITK uses (x, y, z)
    new_spacing = np.array([target_spacing[2], target_spacing[1], target_spacing[0]], dtype=np.float64)
    new_size = np.maximum(1, np.round(orig_size * (orig_spacing / new_spacing)).astype(np.int64))

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(tuple(float(s) for s in new_spacing))
    resampler.SetSize(tuple(int(s) for s in new_size))
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0 if is_mask else -1000)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkBSpline)
    return resampler.Execute(image)


def load_ct_volume(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """
    Load a 3D CT scan from a DICOM directory, .mhd/.raw (LUNA16), or .nii/.nii.gz file.
    Returns (volume_zyx, spacing_zyx).
    """
    import SimpleITK as sitk

    path = Path(path)
    if path.is_dir():
        reader = sitk.ImageSeriesReader()
        dicom_names = reader.GetGDCMSeriesFileNames(str(path))
        if not dicom_names:
            raise FileNotFoundError(f"No DICOM series found in directory: {path}")
        reader.SetFileNames(dicom_names)
        sitk_img = reader.Execute()
    else:
        sitk_img = sitk.ReadImage(str(path))

    spacing_xyz = sitk_img.GetSpacing()
    volume_zyx = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
    spacing_zyx = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))
    return volume_zyx, spacing_zyx


def extract_25d_patch(
    volume_zyx: np.ndarray,
    center_zyx: Tuple[int, int, int],
    patch_size: Tuple[int, int] = (64, 64),
    num_slices: int = 3,
    pad_value: float = 0.0,
) -> np.ndarray:
    """
    Extract a centered 2D (num_slices=1) or 2.5D (num_slices=3: z-1, z, z+1) patch
    from a 3D volume with zero/pad_value boundary padding.
    Returns shape (num_slices, H, W).
    """
    cz, cy, cx = center_zyx
    h, w = patch_size
    depth, height, width = volume_zyx.shape

    half_h, half_w = h // 2, w // 2
    half_s = num_slices // 2
    z_indices = [int(np.clip(cz + dz, 0, depth - 1)) for dz in range(-half_s, -half_s + num_slices)]

    patch = np.full((num_slices, h, w), pad_value, dtype=np.float32)
    y0, y1 = cy - half_h, cy - half_h + h
    x0, x1 = cx - half_w, cx - half_w + w

    src_y0, src_y1 = max(0, y0), min(height, y1)
    src_x0, src_x1 = max(0, x0), min(width, x1)
    dst_y0, dst_y1 = src_y0 - y0, src_y1 - y0
    dst_x0, dst_x1 = src_x0 - x0, src_x1 - x0

    for i, zi in enumerate(z_indices):
        patch[i, dst_y0:dst_y1, dst_x0:dst_x1] = volume_zyx[zi, src_y0:src_y1, src_x0:src_x1]

    return patch


def _generate_single_synthetic_nodule(
    rng: np.random.Generator,
    label: int,
    malignancy_rating: float,
    is_subsolid: bool,
    patch_size: Tuple[int, int] = (64, 64),
    num_slices: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a physiologically inspired synthetic lung CT patch + ROI mask.
    - Benign: smaller, smoother circular contour, homogeneous parenchyma/intensity.
    - Malignant: larger, spiculated/lobulated contour, heterogeneous internal texture.
    - Borderline (malignancy ~ 3) & subsolid mimics: overlapping size, ground-glass halo, higher noise.
    """
    h, w = patch_size
    yy, xx = np.mgrid[0:h, 0:w]
    cy = h / 2.0 + rng.uniform(-4.0, 4.0)
    cx = w / 2.0 + rng.uniform(-4.0, 4.0)
    dy, dx = yy - cy, xx - cx
    theta = np.arctan2(dy, dx)
    dist = np.sqrt(dx**2 + dy**2)

    # Continuous severity factor derived from LIDC-style 1..5 rating
    severity = np.clip((malignancy_rating - 1.0) / 4.0, 0.0, 1.0)

    # Base radius (px ~ mm at 1mm isotropic spacing)
    base_r = rng.normal(loc=6.5 + 7.5 * severity, scale=1.8)
    base_r = float(np.clip(base_r, 4.0, min(h, w) * 0.34))

    # Spiculation & lobulation harmonic perturbations (stronger in malignant nodules)
    n_lobes = int(rng.integers(3, 8))
    spic_amp = base_r * rng.uniform(0.03, 0.08 + 0.24 * severity)
    phase1 = rng.uniform(0, 2 * np.pi)
    phase2 = rng.uniform(0, 2 * np.pi)
    radius_theta = (
        base_r
        + spic_amp * np.cos(n_lobes * theta + phase1)
        + (0.5 * spic_amp) * np.sin((n_lobes + 3) * theta + phase2)
    )
    # Mild eccentricity
    ecc = rng.uniform(0.85, 1.15)
    eff_dist = np.sqrt((dx * ecc) ** 2 + (dy / ecc) ** 2)
    mask = (eff_dist <= radius_theta).astype(np.uint8)

    # Lung parenchyma background (normalized HU around -850 -> ~0.10 in [-1000, 400])
    bg_level = rng.uniform(0.07, 0.14)
    slices = []

    # Optional nearby vessel/pleural mimic to challenge visual saliency (Grad-CAM)
    has_vessel = rng.random() < 0.45
    v_angle = rng.uniform(0, np.pi)
    v_offset = rng.uniform(base_r + 4.0, min(h, w) * 0.42)
    v_dist = np.abs((yy - cy) * np.cos(v_angle) - (xx - cx) * np.sin(v_angle) - v_offset)
    vessel_band = np.exp(-0.5 * (v_dist / rng.uniform(1.2, 2.2)) ** 2) * rng.uniform(0.28, 0.48)

    for s_idx in range(num_slices):
        slice_offset = abs(s_idx - num_slices // 2)
        slice_scale = 1.0 - 0.12 * slice_offset
        slice_mask = (eff_dist <= (radius_theta * slice_scale)).astype(np.float32)

        img = np.full((h, w), bg_level, dtype=np.float32)
        img += gaussian_filter(rng.normal(0.0, 0.04, size=(h, w)).astype(np.float32), sigma=1.2)

        if has_vessel:
            img += vessel_band.astype(np.float32)

        # Nodule intensity profile
        if is_subsolid:
            core_intensity = rng.uniform(0.22, 0.42)
            halo = np.exp(-0.5 * (eff_dist / (base_r * 1.35)) ** 2) * rng.uniform(0.10, 0.20)
            img += halo.astype(np.float32)
        else:
            core_intensity = rng.uniform(0.40, 0.60) + 0.18 * severity

        # Heterogeneous internal texture (higher variance in malignant nodules)
        tex_sigma = 0.03 + 0.09 * severity
        texture = gaussian_filter(rng.normal(0.0, tex_sigma, size=(h, w)).astype(np.float32), sigma=0.9)
        nodule_signal = np.clip(core_intensity + texture, 0.12, 0.98)

        # Soft edge blending
        soft_mask = gaussian_filter(slice_mask, sigma=0.7)
        img = img * (1.0 - soft_mask) + nodule_signal * soft_mask

        # Scanner quantum noise
        img += rng.normal(0.0, 0.025, size=(h, w)).astype(np.float32)
        slices.append(np.clip(img, 0.0, 1.0))

    patch = np.stack(slices, axis=0).astype(np.float32)
    return patch, mask


def generate_synthetic_dataset(cfg: Dict) -> pd.DataFrame:
    """
    Generate a complete patient-grouped synthetic dataset matching LIDC-IDRI schema,
    saving patches/masks to data/processed/patches/ and returning nodule metadata.
    """
    prep = cfg["preprocessing"]
    syn = cfg["synthetic"]
    split_cfg = cfg["splits"]

    processed_dir = Path(cfg["dataset"]["processed_dir"])
    patches_dir = processed_dir / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(split_cfg["seed"])
    patch_size = tuple(prep["patch_size"])
    num_slices = int(prep["num_slices"])

    records: List[Dict] = []
    nodule_counter = 0

    for p_idx in range(int(syn["num_patients"])):
        patient_id = f"LIDC-SYN-{p_idx + 1:04d}"
        # Patient-level risk prior so multi-nodule patients exhibit realistic correlation
        patient_malignant_bias = rng.random() < float(syn["malignant_ratio"])
        n_nodules = int(rng.integers(syn["nodules_per_patient_min"], syn["nodules_per_patient_max"] + 1))

        for _ in range(n_nodules):
            nodule_counter += 1
            nodule_id = f"NOD-{nodule_counter:05d}"

            is_borderline = rng.random() < float(syn["borderline_ratio"])
            if is_borderline:
                malignancy_rating = float(np.round(rng.uniform(split_cfg["borderline_low"], split_cfg["borderline_high"]), 2))
                # Ground-truth biopsy label is noisy around rating 3.0
                prob_mal = 1.0 / (1.0 + np.exp(-2.0 * (malignancy_rating - 3.0)))
                label = int(rng.random() < prob_mal)
            else:
                if patient_malignant_bias and rng.random() < 0.80:
                    label = 1
                    malignancy_rating = float(np.round(rng.uniform(3.6, 5.0), 2))
                elif (not patient_malignant_bias) and rng.random() < 0.85:
                    label = 0
                    malignancy_rating = float(np.round(rng.uniform(1.0, 2.4), 2))
                else:
                    label = int(rng.random() < float(syn["malignant_ratio"]))
                    malignancy_rating = float(
                        np.round(rng.uniform(3.6, 5.0) if label == 1 else rng.uniform(1.0, 2.4), 2)
                    )

            is_subsolid = bool(rng.random() < (0.35 if is_borderline else 0.15))
            patch, mask = _generate_single_synthetic_nodule(
                rng=rng,
                label=label,
                malignancy_rating=malignancy_rating,
                is_subsolid=is_subsolid,
                patch_size=patch_size,
                num_slices=num_slices,
            )

            patch_rel_path = Path("patches") / f"{nodule_id}.npz"
            np.savez_compressed(processed_dir / patch_rel_path, patch=patch, mask=mask)

            records.append(
                {
                    "nodule_id": nodule_id,
                    "patient_id": patient_id,
                    "label": label,
                    "malignancy_rating": malignancy_rating,
                    "is_subsolid": int(is_subsolid),
                    "coord_x": float(np.round(rng.uniform(-120.0, 120.0), 2)),
                    "coord_y": float(np.round(rng.uniform(-100.0, 100.0), 2)),
                    "coord_z": float(np.round(rng.uniform(-250.0, -50.0), 2)),
                    "patch_path": str(patch_rel_path).replace("\\", "/"),
                }
            )

    df = pd.DataFrame(records)
    df.to_csv(processed_dir / "metadata.csv", index=False)
    return df


def prepare_lidc_dataset(cfg: Dict) -> pd.DataFrame:
    """
    Preprocess real LIDC-IDRI / LUNA16 CT scans listed in dataset.metadata_csv.
    Expected CSV columns: nodule_id, patient_id, scan_path, mask_path (optional),
    coord_z, coord_y, coord_x (voxel indices after resampling), label, malignancy_rating.
    """
    import SimpleITK as sitk

    prep = cfg["preprocessing"]
    raw_meta = Path(cfg["dataset"]["metadata_csv"])
    if not raw_meta.exists():
        raise FileNotFoundError(
            f"LIDC metadata CSV not found at {raw_meta}. "
            "Set dataset.mode='synthetic' in configs/dataset_lidc.yaml or provide raw metadata."
        )

    processed_dir = Path(cfg["dataset"]["processed_dir"])
    patches_dir = processed_dir / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    meta_df = pd.read_csv(raw_meta)
    records: List[Dict] = []

    for _, row in meta_df.iterrows():
        scan_path = Path(row["scan_path"])
        sitk_img = sitk.ReadImage(str(scan_path))
        resampled_img = resample_sitk_volume(sitk_img, tuple(prep["target_spacing"]), is_mask=False)
        vol = apply_hu_window(
            sitk.GetArrayFromImage(resampled_img),
            hu_min=float(prep["hu_min"]),
            hu_max=float(prep["hu_max"]),
            out_range=tuple(prep["normalize_range"]),
        )

        cz, cy, cx = int(row["coord_z"]), int(row["coord_y"]), int(row["coord_x"])
        patch = extract_25d_patch(vol, (cz, cy, cx), tuple(prep["patch_size"]), int(prep["num_slices"]))

        if "mask_path" in row and pd.notna(row["mask_path"]) and Path(row["mask_path"]).exists():
            sitk_mask = sitk.ReadImage(str(row["mask_path"]))
            resampled_mask = resample_sitk_volume(sitk_mask, tuple(prep["target_spacing"]), is_mask=True)
            mask_vol = sitk.GetArrayFromImage(resampled_mask)
            mask_patch = extract_25d_patch(mask_vol, (cz, cy, cx), tuple(prep["patch_size"]), num_slices=1)[0]
            mask = (mask_patch > 0).astype(np.uint8)
        else:
            # Fallback circular ROI from diameter_mm if provided
            radius = max(3.0, float(row.get("diameter_mm", 12.0)) / 2.0)
            h, w = prep["patch_size"]
            yy, xx = np.mgrid[0:h, 0:w]
            mask = (((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2) <= radius**2).astype(np.uint8)

        nodule_id = str(row["nodule_id"])
        patch_rel_path = Path("patches") / f"{nodule_id}.npz"
        np.savez_compressed(processed_dir / patch_rel_path, patch=patch, mask=mask)

        rec = row.to_dict()
        rec["patch_path"] = str(patch_rel_path).replace("\\", "/")
        records.append(rec)

    out_df = pd.DataFrame(records)
    out_df.to_csv(processed_dir / "metadata.csv", index=False)
    return out_df


def load_patch_and_mask(processed_dir: Path, patch_rel_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load saved (patch, mask) arrays from a processed .npz file."""
    data = np.load(Path(processed_dir) / patch_rel_path)
    return data["patch"].astype(np.float32), data["mask"].astype(np.uint8)