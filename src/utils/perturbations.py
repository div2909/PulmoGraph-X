from typing import Dict, Literal
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion, center_of_mass


def _make_structuring_element(ndim: int, radius: int) -> np.ndarray:
    """Create a 2D circular or 3D spherical structuring element of given radius."""
    coords = np.ogrid[tuple(slice(-radius, radius + 1) for _ in range(ndim))]
    dist_sq = sum(c**2 for c in coords)
    return dist_sq <= radius**2


def perturb_mask(
    mask: np.ndarray,
    mode: Literal["none", "erode", "dilate"] = "none",
    radius: int = 1,
) -> np.ndarray:
    """
    Apply morphological erosion or dilation to simulate segmentation boundary drift.
    Safeguards against empty masks by preserving the original ROI centroid if eroded away.
    """
    binary_mask = (np.asarray(mask) > 0).astype(np.uint8)
    if mode == "none" or radius <= 0 or binary_mask.sum() == 0:
        return binary_mask

    struct = _make_structuring_element(binary_mask.ndim, radius)

    if mode == "erode":
        perturbed = binary_erosion(binary_mask, structure=struct).astype(np.uint8)
        if perturbed.sum() == 0:
            # Keep a tiny 3x3 (or 3x3x3) anchor at the original centroid so radiomics never fails
            centroid = tuple(int(round(c)) for c in center_of_mass(binary_mask))
            slices = tuple(
                slice(max(0, c - 1), min(dim, c + 2))
                for c, dim in zip(centroid, binary_mask.shape)
            )
            perturbed[slices] = 1
        return perturbed

    if mode == "dilate":
        perturbed = binary_dilation(binary_mask, structure=struct).astype(np.uint8)
        return perturbed

    raise ValueError(f"Unsupported perturbation mode: {mode}. Use 'none', 'erode', or 'dilate'.")


def split_borderline_cohorts(
    df: pd.DataFrame,
    rating_col: str = "malignancy_rating",
    low: float = 2.5,
    high: float = 3.5,
) -> Dict[str, pd.DataFrame]:
    """
    Partition nodule metadata into clear benign, borderline (malignancy ~ 3),
    clear malignant, and optional subsolid/hard-mimic cohorts.
    """
    if rating_col not in df.columns:
        raise KeyError(f"Column '{rating_col}' not found in dataframe.")

    ratings = df[rating_col].astype(float)
    cohorts = {
        "all": df.copy(),
        "clear_benign": df[ratings < low].copy(),
        "borderline": df[(ratings >= low) & (ratings <= high)].copy(),
        "clear_malignant": df[ratings > high].copy(),
        "clear_only": df[(ratings < low) | (ratings > high)].copy(),
    }

    if "is_subsolid" in df.columns:
        cohorts["subsolid_mimics"] = df[df["is_subsolid"].astype(bool)].copy()

    return cohorts