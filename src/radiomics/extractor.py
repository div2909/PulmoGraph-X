import logging
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, sobel
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label as cc_label, regionprops
from tqdm import tqdm

from src.datasets.ct_loader import load_patch_and_mask
from src.utils.perturbations import perturb_mask

# Silence verbose PyRadiomics warnings
logging.getLogger("radiomics").setLevel(logging.ERROR)


def _extract_fallback_descriptors(image_2d: np.ndarray, mask_2d: np.ndarray) -> Dict[str, float]:
    """
    Pure-NumPy/SciPy/skimage quantitative radiomics descriptors covering:
    - Shape2D (area, perimeter, circularity, compactness, eccentricity, solidity, major/minor axis, elongation)
    - First-order intensity (mean, std, median, IQR, skewness, kurtosis, energy, entropy, quantiles, rim contrast)
    - GLCM texture (contrast, dissimilarity, homogeneity, energy, correlation, ASM)
    - Run-length / zone heterogeneity proxies (local gradient magnitude, high-intensity zone fraction)
    """
    img = np.asarray(image_2d, dtype=np.float64)
    mask = (np.asarray(mask_2d) > 0).astype(np.uint8)

    if mask.sum() == 0:
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
        mask[max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2] = 1

    roi_vals = img[mask > 0]
    bg_vals = img[mask == 0]
    feats: Dict[str, float] = {}

    # 1. Shape2D descriptors
    labeled = cc_label(mask)
    props = regionprops(labeled, intensity_image=img)
    largest = max(props, key=lambda p: p.area)

    area = float(largest.area)
    perimeter = float(max(largest.perimeter, 1e-6))
    circularity = float(4.0 * np.pi * area / (perimeter**2))
    major_axis = float(max(largest.axis_major_length, 1e-6))
    minor_axis = float(largest.axis_minor_length)
    elongation = float(minor_axis / major_axis)
    dist_map = distance_transform_edt(mask)

    feats["shape2D_Area"] = area
    feats["shape2D_Perimeter"] = perimeter
    feats["shape2D_Circularity"] = circularity
    feats["shape2D_PerimeterSurfaceRatio"] = float(perimeter / max(area, 1.0))
    feats["shape2D_Eccentricity"] = float(largest.eccentricity)
    feats["shape2D_Solidity"] = float(largest.solidity)
    feats["shape2D_Extent"] = float(largest.extent)
    feats["shape2D_MajorAxisLength"] = major_axis
    feats["shape2D_MinorAxisLength"] = minor_axis
    feats["shape2D_Elongation"] = elongation
    feats["shape2D_MaxInscribedRadius"] = float(dist_map.max())

    # 2. First-order intensity descriptors
    q10, q25, q50, q75, q90 = np.percentile(roi_vals, [10, 25, 50, 75, 90])
    hist, _ = np.histogram(roi_vals, bins=32, range=(0.0, 1.0), density=False)
    hist_probs = hist.astype(np.float64) / max(hist.sum(), 1.0)
    nz_probs = hist_probs[hist_probs > 0]
    fo_entropy = float(-np.sum(nz_probs * np.log2(nz_probs))) if len(nz_probs) > 0 else 0.0

    feats["firstorder_Mean"] = float(np.mean(roi_vals))
    feats["firstorder_Std"] = float(np.std(roi_vals))
    feats["firstorder_Variance"] = float(np.var(roi_vals))
    feats["firstorder_Median"] = float(q50)
    feats["firstorder_IQR"] = float(q75 - q25)
    feats["firstorder_10Percentile"] = float(q10)
    feats["firstorder_90Percentile"] = float(q90)
    feats["firstorder_Range"] = float(roi_vals.max() - roi_vals.min())
    feats["firstorder_RootMeanSquared"] = float(np.sqrt(np.mean(roi_vals**2)))
    feats["firstorder_Energy"] = float(np.sum(roi_vals**2))
    feats["firstorder_Entropy"] = fo_entropy
    feats["firstorder_Uniformity"] = float(np.sum(hist_probs**2))
    feats["firstorder_Skewness"] = float(skew(roi_vals)) if roi_vals.size > 2 else 0.0
    feats["firstorder_Kurtosis"] = float(kurtosis(roi_vals)) if roi_vals.size > 3 else 0.0
    feats["firstorder_RimContrast"] = float(np.mean(roi_vals) - (np.mean(bg_vals) if bg_vals.size > 0 else 0.0))

    # 3. GLCM texture features inside ROI bounding box
    min_r, min_c, max_r, max_c = largest.bbox
    sub_img = img[min_r:max_r, min_c:max_c]
    levels = 16
    quantized = np.clip(np.floor(sub_img * (levels - 1)), 0, levels - 1).astype(np.uint8)
    if quantized.shape[0] >= 2 and quantized.shape[1] >= 2:
        glcm = graycomatrix(
            quantized,
            distances=[1, 2],
            angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=levels,
            symmetric=True,
            normed=True,
        )
        for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
            val = graycoprops(glcm, prop)
            feats[f"glcm_{prop}_mean"] = float(np.mean(val))
            feats[f"glcm_{prop}_std"] = float(np.std(val))
    else:
        for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
            feats[f"glcm_{prop}_mean"] = 0.0
            feats[f"glcm_{prop}_std"] = 0.0

    # 4. Boundary gradient & zone heterogeneity proxies (NGTDM / GLSZM style)
    gx = sobel(img, axis=1)
    gy = sobel(img, axis=0)
    grad_mag = np.hypot(gx, gy)
    boundary_ring = (dist_map > 0) & (dist_map <= 2.0)

    feats["gradient_MeanROI"] = float(np.mean(grad_mag[mask > 0]))
    feats["gradient_StdROI"] = float(np.std(grad_mag[mask > 0]))
    feats["gradient_BoundaryMean"] = float(np.mean(grad_mag[boundary_ring])) if boundary_ring.any() else 0.0
    feats["zone_HighIntensityFrac"] = float(np.mean(roi_vals > np.percentile(img, 75)))
    feats["zone_CoreToRimRatio"] = float(
        (np.mean(img[dist_map > 2.0]) if (dist_map > 2.0).any() else np.mean(roi_vals))
        / max(float(np.mean(img[boundary_ring])) if boundary_ring.any() else 1e-4, 1e-4)
    )

    # Replace any NaN/inf safely
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in feats.items()}


class RadiomicsExtractor:
    """Extracts PyRadiomics features with automatic pure-Python fallback."""

    def __init__(self, cfg: Dict):
        self.cfg = cfg.get("extraction", cfg)
        self.use_pyradiomics = bool(self.cfg.get("use_pyradiomics", True))
        self.fallback_on_error = bool(self.cfg.get("fallback_on_error", True))
        self.backend = "fallback"
        self._extractor = None

        if self.use_pyradiomics:
            self._init_pyradiomics()

    def _init_pyradiomics(self) -> None:
        try:
            from radiomics import featureextractor

            params = {
                "binWidth": self.cfg.get("binWidth", 25),
                "force2D": bool(self.cfg.get("force2D", True)),
            }
            extractor = featureextractor.RadiomicsFeatureExtractor(**params)
            extractor.disableAllFeatures()
            for fc in self.cfg.get("feature_classes", ["shape2D", "firstorder", "glcm"]):
                try:
                    extractor.enableFeatureClassByName(fc)
                except Exception:
                    pass
            self._extractor = extractor
            self.backend = "pyradiomics"
        except Exception as exc:
            if not self.fallback_on_error:
                raise RuntimeError(f"Failed to initialize PyRadiomics: {exc}") from exc
            self.backend = "fallback"

    def extract_single(self, patch: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract radiomics dictionary from a (C, H, W) or (H, W) patch and binary (H, W) mask."""
        image_2d = patch[patch.shape[0] // 2] if patch.ndim == 3 else patch

        if self.backend == "pyradiomics" and self._extractor is not None:
            try:
                import SimpleITK as sitk

                # Scale [0, 1] patch back to pseudo-HU range so binWidth=25 yields rich quantization
                scaled_img = (image_2d.astype(np.float32) * 1400.0) - 1000.0
                sitk_img = sitk.GetImageFromArray(scaled_img[None, :, :])
                sitk_mask = sitk.GetImageFromArray((mask > 0).astype(np.uint8)[None, :, :])
                sitk_img.SetSpacing((1.0, 1.0, 1.0))
                sitk_mask.SetSpacing((1.0, 1.0, 1.0))

                raw = self._extractor.execute(sitk_img, sitk_mask)
                feats = {}
                for k, v in raw.items():
                    if k.startswith("diagnostics_"):
                        continue
                    val = float(np.asarray(v).item())
                    feats[k] = val if np.isfinite(val) else 0.0
                if feats:
                    return feats
            except Exception:
                if not self.fallback_on_error:
                    raise

        return _extract_fallback_descriptors(image_2d, mask)

    def extract_dataset(
        self,
        metadata_df: pd.DataFrame,
        processed_dir: Path,
        perturb_mode: str = "none",
        perturb_radius: int = 0,
        show_progress: bool = True,
    ) -> pd.DataFrame:
        """Batch-extract radiomics features for all nodules in metadata_df."""
        rows: List[Dict] = []
        iterator = metadata_df.itertuples(index=False)
        if show_progress:
            iterator = tqdm(iterator, total=len(metadata_df), desc=f"Radiomics ({self.backend}, {perturb_mode})")

        for row in iterator:
            patch, mask = load_patch_and_mask(processed_dir, row.patch_path)
            if perturb_mode != "none" and perturb_radius > 0:
                mask = perturb_mask(mask, mode=perturb_mode, radius=perturb_radius)
            feats = self.extract_single(patch, mask)
            feats["nodule_id"] = row.nodule_id
            feats["patient_id"] = row.patient_id
            rows.append(feats)

        feat_df = pd.DataFrame(rows)
        # Put ID columns first
        id_cols = ["nodule_id", "patient_id"]
        other_cols = sorted([c for c in feat_df.columns if c not in id_cols])
        return feat_df[id_cols + other_cols]