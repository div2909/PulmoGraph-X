import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from huggingface_hub import hf_hub_download
from scipy.ndimage import center_of_mass
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ct_loader import apply_hu_window, extract_25d_patch, resample_sitk_volume
from src.datasets.splits import create_patient_grouped_splits, save_splits
from src.utils.perturbations import split_borderline_cohorts
from src.utils.seed import seed_everything

REPO_ID = "MedOtter/LIDC-IDRI"


def compute_continuous_ratings(
    nodules_df: pd.DataFrame,
    annotations_csv: Path,
) -> pd.DataFrame:
    """
    Compute continuous mean malignancy & texture ratings per (case_id, nodule_id)
    from annotations.csv when available, falling back cleanly to nodules.csv.
    """
    df = nodules_df.copy()
    df["malignancy_rating"] = pd.to_numeric(df["malignancy_score"], errors="coerce")
    df["texture_mean"] = pd.to_numeric(df["texture_score"], errors="coerce")

    if annotations_csv.exists():
        ann = pd.read_csv(annotations_csv)
        mal_col = next((c for c in ("malignancy_score", "malignancy") if c in ann.columns), None)
        tex_col = next((c for c in ("texture_score", "texture") if c in ann.columns), None)

        if "case_id" in ann.columns and "nodule_id" in ann.columns:
            agg_cols = {}
            if mal_col:
                ann[mal_col] = pd.to_numeric(ann[mal_col], errors="coerce")
                agg_cols[mal_col] = "mean"
            if tex_col:
                ann[tex_col] = pd.to_numeric(ann[tex_col], errors="coerce")
                agg_cols[tex_col] = "mean"

            if agg_cols:
                grouped = ann.groupby(["case_id", "nodule_id"], as_index=False).agg(agg_cols)
                rename_map = {}
                if mal_col:
                    rename_map[mal_col] = "_ann_mal_mean"
                if tex_col:
                    rename_map[tex_col] = "_ann_tex_mean"
                grouped = grouped.rename(columns=rename_map)

                df = df.merge(grouped, on=["case_id", "nodule_id"], how="left")
                if "_ann_mal_mean" in df.columns:
                    df["malignancy_rating"] = df["_ann_mal_mean"].fillna(df["malignancy_rating"])
                if "_ann_tex_mean" in df.columns:
                    df["texture_mean"] = df["_ann_tex_mean"].fillna(df["texture_mean"])
                df = df.drop(columns=[c for c in ("_ann_mal_mean", "_ann_tex_mean") if c in df.columns])

    df["malignancy_rating"] = df["malignancy_rating"].round(2)
    df["texture_mean"] = df["texture_mean"].fillna(4.0).round(2)
    return df


def select_balanced_scans(
    scans_df: pd.DataFrame,
    nodules_df: pd.DataFrame,
    max_scans: int,
    seed: int = 42,
) -> List[str]:
    """
    Choose a balanced subset of case_ids containing clear benign, clear malignant,
    and borderline nodules so we never waste bandwidth on empty or single-class scans.
    """
    rng = np.random.default_rng(seed)
    valid_cases = set(scans_df[scans_df["has_seg"] == True]["case_id"].astype(str))
    sub = nodules_df[nodules_df["case_id"].astype(str).isin(valid_cases)].copy()

    case_stats = (
        sub.groupby(["case_id", "patient_id"], as_index=False)
        .agg(
            max_mal=("malignancy_rating", "max"),
            min_mal=("malignancy_rating", "min"),
            n_nods=("nodule_id", "count"),
        )
        .drop_duplicates(subset=["patient_id"])
    )

    malignant_cases = case_stats[case_stats["max_mal"] > 3.2]["case_id"].tolist()
    benign_cases = case_stats[case_stats["max_mal"] < 2.8]["case_id"].tolist()
    borderline_cases = case_stats[
        (case_stats["max_mal"] >= 2.8) & (case_stats["max_mal"] <= 3.2)
    ]["case_id"].tolist()

    rng.shuffle(malignant_cases)
    rng.shuffle(benign_cases)
    rng.shuffle(borderline_cases)

    n_mal = int(round(max_scans * 0.42))
    n_ben = int(round(max_scans * 0.42))
    n_bor = max(0, max_scans - n_mal - n_ben)

    chosen = malignant_cases[:n_mal] + benign_cases[:n_ben] + borderline_cases[:n_bor]
    if len(chosen) < max_scans:
        remaining = [
            c for c in (malignant_cases + benign_cases + borderline_cases) if c not in set(chosen)
        ]
        chosen.extend(remaining[: max_scans - len(chosen)])

    return chosen[:max_scans]


def download_case_nifti(case_id: str, raw_dir: Path) -> Tuple[Path, Path]:
    """Download one CT volume and its instance consensus mask from MedOtter/LIDC-IDRI."""
    img_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=f"images/{case_id}.nii.gz",
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
    )
    mask_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=f"masks_instance/{case_id}.nii.gz",
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
    )
    return img_path, mask_path


def _flush_resume_state(
    records: List[Dict],
    done_cases_ordered: List[str],
    partial_csv: Path,
    done_txt: Path,
) -> None:
    """Atomically save progress after each scan so Ctrl+C never corrupts state."""
    tmp_csv = partial_csv.with_suffix(".csv.tmp")
    pd.DataFrame(records).to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, partial_csv)

    tmp_txt = done_txt.with_suffix(".txt.tmp")
    tmp_txt.write_text("\n".join(done_cases_ordered) + ("\n" if done_cases_ordered else ""), encoding="utf-8")
    os.replace(tmp_txt, done_txt)


def _max_nodule_counter(records: List[Dict], patches_dir: Path) -> int:
    max_id = 0
    for rec in records:
        uid = str(rec.get("nodule_id", ""))
        if uid.startswith("LIDC-"):
            try:
                max_id = max(max_id, int(uid.split("-")[-1]))
            except ValueError:
                pass
    for p in patches_dir.glob("LIDC-*.npz"):
        try:
            max_id = max(max_id, int(p.stem.split("-")[-1]))
        except ValueError:
            pass
    return max_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Selectively download & preprocess MedOtter/LIDC-IDRI NIfTI volumes for PulmoGraph-X."
    )
    parser.add_argument("--config", type=str, default="configs/dataset_lidc.yaml")
    parser.add_argument("--raw-dir", type=str, default="data/raw/medotter_lidc")
    parser.add_argument("--max-scans", type=int, default=120, help="Number of balanced CT scans to download.")
    parser.add_argument(
        "--min-annotators",
        type=int,
        default=3,
        help="Minimum agreeing radiologists per nodule (3 = default LIDC-IDRI consensus).",
    )
    parser.add_argument(
        "--drop-exact-3",
        action="store_true",
        help="Exclude exact malignancy_rating == 3.0 ties (standard LIDC-IDRI clear-label protocol).",
    )
    parser.add_argument(
        "--cleanup-raw",
        action="store_true",
        help="Delete each .nii.gz immediately after saving its compact .npz patch to save disk space.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from medotter_done_cases.txt and metadata_partial.csv without wiping saved patches.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    prep = cfg["preprocessing"]
    split_cfg = cfg["splits"]
    seed = int(split_cfg["seed"])
    seed_everything(seed)

    raw_dir = Path(args.raw_dir)
    scans_csv = raw_dir / "scans.csv"
    nodules_csv = raw_dir / "nodules.csv"
    annotations_csv = raw_dir / "annotations.csv"

    if not scans_csv.exists() or not nodules_csv.exists():
        raise FileNotFoundError(
            f"Missing scans.csv or nodules.csv in {raw_dir}. Download metadata tables first."
        )

    scans_df = pd.read_csv(scans_csv)
    nodules_df = pd.read_csv(nodules_csv)
    nodules_df = compute_continuous_ratings(nodules_df, annotations_csv)

    nodules_df = nodules_df[
        (nodules_df["n_annotations"] >= args.min_annotators)
        & (nodules_df["malignancy_rating"].notna())
        & (nodules_df["consensus_voxels"] >= 16)
    ].copy()

    if "in_default_gt" in nodules_df.columns and args.min_annotators >= 3:
        nodules_df = nodules_df[nodules_df["in_default_gt"] == True].copy()

    if args.drop_exact_3:
        before = len(nodules_df)
        nodules_df = nodules_df[nodules_df["malignancy_rating"] != 3.0].copy()
        print(f"[medotter] Dropped exact 3.0 ties: {before} -> {len(nodules_df)} nodules.")

    selected_cases = select_balanced_scans(scans_df, nodules_df, max_scans=args.max_scans, seed=seed)
    print(f"[medotter] Selected {len(selected_cases)} balanced CT scans from {REPO_ID}.")

    processed_dir = Path(cfg["dataset"]["processed_dir"])
    patches_dir = processed_dir / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)
    partial_csv = processed_dir / "metadata_partial.csv"
    done_txt = processed_dir / "medotter_done_cases.txt"

    records: List[Dict] = []
    done_cases_ordered: List[str] = []
    done_cases_set = set()

    if args.resume and done_txt.exists() and partial_csv.exists():
        done_cases_ordered = [
            line.strip() for line in done_txt.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        done_cases_set = set(done_cases_ordered)
        if partial_csv.stat().st_size > 0:
            records = pd.read_csv(partial_csv).to_dict("records")
        nodule_counter = _max_nodule_counter(records, patches_dir)
        remaining_count = sum(1 for c in selected_cases if str(c) not in done_cases_set)
        print(
            f"[medotter] RESUMING: {len(done_cases_set)} scans / {len(records)} nodules already saved "
            f"(next ID: LIDC-{nodule_counter + 1:05d}, remaining scans: {remaining_count})."
        )
    else:
        for old_npz in patches_dir.glob("*.npz"):
            old_npz.unlink()
        for f_old in (partial_csv, done_txt):
            if f_old.exists():
                f_old.unlink()
        nodule_counter = 0

    target_spacing = tuple(float(s) for s in prep["target_spacing"])
    patch_size = tuple(int(p) for p in prep["patch_size"])
    num_slices = int(prep["num_slices"])

    try:
        for case_id in tqdm(selected_cases, desc="Downloading & extracting MedOtter LIDC-IDRI"):
            cid_str = str(case_id)
            if cid_str in done_cases_set:
                continue

            case_nods = nodules_df[nodules_df["case_id"].astype(str) == cid_str]
            if case_nods.empty:
                done_cases_set.add(cid_str)
                done_cases_ordered.append(cid_str)
                _flush_resume_state(records, done_cases_ordered, partial_csv, done_txt)
                continue

            img_path: Optional[Path] = None
            mask_path: Optional[Path] = None
            case_ok = False
            try:
                img_path, mask_path = download_case_nifti(cid_str, raw_dir)

                sitk_img = sitk.ReadImage(str(img_path))
                sitk_mask = sitk.ReadImage(str(mask_path))

                res_img = resample_sitk_volume(sitk_img, target_spacing, is_mask=False)
                res_mask = resample_sitk_volume(sitk_mask, target_spacing, is_mask=True)

                vol_hu = sitk.GetArrayFromImage(res_img)
                vol_norm = apply_hu_window(
                    vol_hu,
                    hu_min=float(prep["hu_min"]),
                    hu_max=float(prep["hu_max"]),
                    out_range=tuple(prep["normalize_range"]),
                )
                inst_vol = sitk.GetArrayFromImage(res_mask).astype(np.int32)

                for _, row in case_nods.iterrows():
                    nid = int(row["nodule_id"])
                    bin_mask = (inst_vol == nid).astype(np.uint8)
                    if int(bin_mask.sum()) < 9:
                        continue

                    cz, cy, cx = [int(round(c)) for c in center_of_mass(bin_mask)]
                    patch = extract_25d_patch(
                        vol_norm, (cz, cy, cx), patch_size=patch_size, num_slices=num_slices
                    )
                    mask_2d = extract_25d_patch(
                        bin_mask, (cz, cy, cx), patch_size=patch_size, num_slices=1
                    )[0]
                    mask_2d = (mask_2d > 0).astype(np.uint8)
                    if int(mask_2d.sum()) < 4:
                        continue

                    mal_rating = float(row["malignancy_rating"])
                    tex_mean = float(row["texture_mean"])
                    is_subsolid = int(tex_mean <= 3.5)
                    label = 1 if mal_rating >= 3.0 else 0

                    phys_x, phys_y, phys_z = res_img.TransformIndexToPhysicalPoint((cx, cy, cz))

                    nodule_counter += 1
                    nodule_uid = f"LIDC-{nodule_counter:05d}"
                    patch_rel_path = Path("patches") / f"{nodule_uid}.npz"
                    np.savez_compressed(processed_dir / patch_rel_path, patch=patch, mask=mask_2d)

                    records.append(
                        {
                            "nodule_id": nodule_uid,
                            "patient_id": str(row["patient_id"]),
                            "case_id": cid_str,
                            "label": label,
                            "malignancy_rating": mal_rating,
                            "is_subsolid": is_subsolid,
                            "num_annotators": int(row["n_annotations"]),
                            "texture_mean": tex_mean,
                            "coord_x": round(float(phys_x), 2),
                            "coord_y": round(float(phys_y), 2),
                            "coord_z": round(float(phys_z), 2),
                            "patch_path": str(patch_rel_path).replace("\\", "/"),
                        }
                    )
                case_ok = True
            except Exception as exc:
                print(f"[medotter] Skipping {cid_str}: {exc}")
            finally:
                if args.cleanup_raw:
                    for p in (img_path, mask_path):
                        if p is not None and p.exists():
                            try:
                                p.unlink()
                            except OSError:
                                pass

            if case_ok:
                done_cases_set.add(cid_str)
                done_cases_ordered.append(cid_str)
                _flush_resume_state(records, done_cases_ordered, partial_csv, done_txt)

    except KeyboardInterrupt:
        _flush_resume_state(records, done_cases_ordered, partial_csv, done_txt)
        print(
            f"\n[medotter] PAUSED cleanly: {len(done_cases_ordered)}/{len(selected_cases)} scans "
            f"({len(records)} nodules) saved. Re-run with `--resume` to continue."
        )
        return

    if len(records) < 25:
        raise RuntimeError(f"Only extracted {len(records)} nodules. Increase --max-scans.")

    metadata_df = pd.DataFrame(records)
    metadata_df.to_csv(processed_dir / "metadata.csv", index=False)

    train_df, val_df, test_df = create_patient_grouped_splits(
        metadata_df,
        patient_col=split_cfg["patient_id_col"],
        label_col=split_cfg["label_col"],
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        seed=seed,
    )
    save_splits(train_df, val_df, test_df, processed_dir)

    cohorts = split_borderline_cohorts(
        metadata_df,
        rating_col=split_cfg["rating_col"],
        low=float(split_cfg["borderline_low"]),
        high=float(split_cfg["borderline_high"]),
    )

    print(
        f"\n[medotter] Done! Real nodules={len(metadata_df)} | "
        f"Train={len(train_df)} ({train_df['patient_id'].nunique()} pts, mal={train_df['label'].mean():.2f}) | "
        f"Val={len(val_df)} ({val_df['patient_id'].nunique()} pts, mal={val_df['label'].mean():.2f}) | "
        f"Test={len(test_df)} ({test_df['patient_id'].nunique()} pts, mal={test_df['label'].mean():.2f})"
    )
    print(
        f"[medotter] Cohorts -> Clear Benign={len(cohorts['clear_benign'])}, "
        f"Borderline (~3)={len(cohorts['borderline'])}, "
        f"Clear Malignant={len(cohorts['clear_malignant'])}, "
        f"Subsolid={int(metadata_df['is_subsolid'].sum())}"
    )


if __name__ == "__main__":
    main()