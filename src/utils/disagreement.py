from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def enrich_with_annotator_disagreement(
    df: pd.DataFrame,
    annotations_csv: Path = Path("data/raw/medotter_lidc/annotations.csv"),
    nodules_csv: Path = Path("data/raw/medotter_lidc/nodules.csv"),
) -> pd.DataFrame:
    """
    Attach per-nodule radiologist disagreement metrics (`annotator_std`, `annotator_range`,
    `agreement_weight`, `mask_iou`) and 5-class ordinal label (`ordinal_label` in 0..4).
    """
    out = df.copy()

    # Ordinal class 0..4 corresponding to LIDC consensus malignancy 1..5
    if "malignancy_rating" in out.columns:
        ratings = pd.to_numeric(out["malignancy_rating"], errors="coerce").fillna(3.0)
        out["ordinal_label"] = np.clip(np.rint(ratings).astype(int), 1, 5) - 1
    else:
        out["ordinal_label"] = (out["label"].astype(int) * 4).clip(0, 4)

    out["annotator_std"] = 0.0
    out["annotator_range"] = 0.0
    out["agreement_weight"] = 1.0
    out["mask_iou"] = np.nan

    if "case_id" not in out.columns or not Path(annotations_csv).exists():
        return out

    ann = pd.read_csv(annotations_csv, usecols=["case_id", "nodule_id", "malignancy_score"])
    ann["case_id"] = ann["case_id"].astype(str)
    ann["malignancy_score"] = pd.to_numeric(ann["malignancy_score"], errors="coerce")
    ann = ann.dropna(subset=["malignancy_score"])

    agg = (
        ann.groupby(["case_id", "nodule_id"], as_index=False)
        .agg(
            ann_mean=("malignancy_score", "mean"),
            ann_std=("malignancy_score", lambda s: float(np.std(s, ddof=0))),
            ann_range=("malignancy_score", lambda s: float(np.max(s) - np.min(s))),
            ann_count=("malignancy_score", "count"),
        )
    )

    if Path(nodules_csv).exists():
        nod = pd.read_csv(
            nodules_csv,
            usecols=["case_id", "nodule_id", "intersection_voxels", "union_voxels"],
        )
        nod["case_id"] = nod["case_id"].astype(str)
        nod["mask_iou"] = nod["intersection_voxels"] / nod["union_voxels"].clip(lower=1.0)
        agg = agg.merge(nod[["case_id", "nodule_id", "mask_iou"]], on=["case_id", "nodule_id"], how="left")
    else:
        agg["mask_iou"] = np.nan

    by_case = {cid: grp.reset_index(drop=True) for cid, grp in agg.groupby("case_id")}

    stds, ranges, weights, ious = [], [], [], []
    for _, row in out.iterrows():
        cid = str(row["case_id"])
        cand = by_case.get(cid)
        if cand is None or cand.empty:
            stds.append(0.0)
            ranges.append(0.0)
            weights.append(1.0)
            ious.append(np.nan)
            continue

        r_val = float(row["malignancy_rating"]) if "malignancy_rating" in row and pd.notna(row["malignancy_rating"]) else 3.0
        n_ann = float(row["num_annotators"]) if "num_annotators" in row and pd.notna(row["num_annotators"]) else 0.0

        # Match nodule within scan by consensus rating + annotator count
        dist = (cand["ann_mean"] - r_val).abs() + 0.05 * (cand["ann_count"] - n_ann).abs()
        best = cand.iloc[int(dist.idxmin())]

        sd = float(best["ann_std"])
        stds.append(sd)
        ranges.append(float(best["ann_range"]))
        weights.append(float(1.0 / (1.0 + sd)))
        ious.append(float(best["mask_iou"]) if pd.notna(best["mask_iou"]) else np.nan)

    out["annotator_std"] = stds
    out["annotator_range"] = ranges
    out["agreement_weight"] = weights
    out["mask_iou"] = ious
    return out