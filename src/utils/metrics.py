from typing import Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_predictive_entropy(probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Compute binary predictive entropy H(p) for malignant probabilities p in [0, 1].
    When normalize=True, divides by ln(2) so values lie cleanly in [0, 1].
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    if normalize:
        entropy = entropy / np.log(2.0)
    return entropy


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) for binary probabilities."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)

    if len(y_true) == 0:
        return float("nan")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)

        bin_count = int(np.sum(mask))
        if bin_count > 0:
            bin_acc = float(np.mean(y_true[mask] == (y_prob[mask] >= 0.5)))
            # Confidence of the predicted class
            conf = np.where(y_prob[mask] >= 0.5, y_prob[mask], 1.0 - y_prob[mask])
            bin_conf = float(np.mean(conf))
            ece += (bin_count / n) * abs(bin_acc - bin_conf)

    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute full clinical classification and calibration metric suite."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    if len(y_true) == 0:
        return {
            "count": 0,
            "roc_auc": float("nan"),
            "accuracy": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "f1": float("nan"),
            "ece": float("nan"),
            "mean_entropy": float("nan"),
        }

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")

    unique_classes = np.unique(y_true)
    if len(unique_classes) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    else:
        roc_auc = float("nan")

    entropies = compute_predictive_entropy(y_prob, normalize=True)

    return {
        "count": int(len(y_true)),
        "roc_auc": roc_auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ece": compute_ece(y_true, y_prob),
        "mean_entropy": float(np.mean(entropies)),
    }