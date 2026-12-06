import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.splits import create_patient_grouped_splits, verify_zero_patient_leakage


def test_patient_grouped_splits_have_zero_overlap():
    rng = np.random.default_rng(42)
    rows = []
    nodule_idx = 0
    for p in range(60):
        pid = f"PAT-{p:03d}"
        patient_label = int(p % 2 == 0)
        for _ in range(int(rng.integers(1, 5))):
            nodule_idx += 1
            rows.append(
                {
                    "nodule_id": f"NOD-{nodule_idx:04d}",
                    "patient_id": pid,
                    "label": patient_label,
                }
            )
    df = pd.DataFrame(rows)

    train_df, val_df, test_df = create_patient_grouped_splits(
        df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0

    train_p = set(train_df["patient_id"])
    val_p = set(val_df["patient_id"])
    test_p = set(test_df["patient_id"])

    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)

    # Should not raise
    verify_zero_patient_leakage(train_df, val_df, test_df)


def test_verify_zero_patient_leakage_catches_overlap():
    train_df = pd.DataFrame({"patient_id": ["P1", "P2"], "label": [0, 1]})
    val_df = pd.DataFrame({"patient_id": ["P2", "P3"], "label": [1, 0]})
    test_df = pd.DataFrame({"patient_id": ["P4"], "label": [0]})

    with pytest.raises(AssertionError, match="Patient leakage detected"):
        verify_zero_patient_leakage(train_df, val_df, test_df)