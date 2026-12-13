from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def verify_zero_patient_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    patient_col: str = "patient_id",
) -> None:
    """Raise AssertionError if any patient_id appears in more than one split."""
    train_p = set(train_df[patient_col].unique())
    val_p = set(val_df[patient_col].unique())
    test_p = set(test_df[patient_col].unique())

    overlap_tv = train_p & val_p
    overlap_tt = train_p & test_p
    overlap_vt = val_p & test_p

    if overlap_tv or overlap_tt or overlap_vt:
        raise AssertionError(
            f"Patient leakage detected! "
            f"train∩val={len(overlap_tv)}, train∩test={len(overlap_tt)}, val∩test={len(overlap_vt)}"
        )


def create_patient_grouped_splits(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    label_col: str = "label",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate leakage-free patient-grouped train/val/test splits stratified by
    patient-level malignancy presence (max label per patient).
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-4):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    patient_summary = df.groupby(patient_col)[label_col].max().reset_index()

    # Convert explicitly to pure NumPy arrays so PyArrow-backed pandas string dtypes
    # never break scikit-learn's train_test_split array indexing
    patients = np.asarray(patient_summary[patient_col].tolist(), dtype=object)
    strat_labels = np.asarray(patient_summary[label_col].to_numpy(), dtype=np.int64)

    # Check if stratification is feasible (at least 2 samples per class)
    stratify_first = strat_labels if np.min(np.bincount(strat_labels)) >= 2 else None
    train_patients, temp_patients, _, temp_labels = train_test_split(
        patients,
        strat_labels,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
        stratify=stratify_first,
    )

    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    stratify_second = temp_labels if np.min(np.bincount(temp_labels)) >= 2 else None
    val_patients, test_patients = train_test_split(
        temp_patients,
        test_size=(1.0 - val_fraction_of_temp),
        random_state=seed,
        stratify=stratify_second,
    )

    train_df = df[df[patient_col].isin(set(train_patients))].copy().reset_index(drop=True)
    val_df = df[df[patient_col].isin(set(val_patients))].copy().reset_index(drop=True)
    test_df = df[df[patient_col].isin(set(test_patients))].copy().reset_index(drop=True)

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    verify_zero_patient_leakage(train_df, val_df, test_df, patient_col=patient_col)
    return train_df, val_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> Dict[str, Path]:
    """Persist train/val/test split CSVs and combined manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "train": output_dir / "train_split.csv",
        "val": output_dir / "val_split.csv",
        "test": output_dir / "test_split.csv",
        "all": output_dir / "splits_all.csv",
    }
    train_df.to_csv(paths["train"], index=False)
    val_df.to_csv(paths["val"], index=False)
    test_df.to_csv(paths["test"], index=False)
    pd.concat([train_df, val_df, test_df], ignore_index=True).to_csv(paths["all"], index=False)
    return paths