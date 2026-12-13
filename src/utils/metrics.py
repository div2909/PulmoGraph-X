from typing import Dict, Tuple
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)


def compute_predictive_entropy(probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Compute binary predictive entropy H(p) for malignant probabilities p in [0, 1]."""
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
        mask = (y_prob >= low) & (y_prob <= high) if i == n_bins - 1 else (y_prob >= low) & (y_prob < high)
        bin_count = int(np.sum(mask))
        if bin_count > 0:
            bin_acc = float(np.mean(y_true[mask] == (y_prob[mask] >= 0.5)))
            conf = np.where(y_prob[mask] >= 0.5, y_prob[mask], 1.0 - y_prob[mask])
            ece += (bin_count / n) * abs(bin_acc - float(np.mean(conf)))

    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute full classification, confusion-matrix, and calibration metric suite."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(np.int64)

    if len(y_true) == 0:
        return {
            "count": 0, "tn": 0, "fp": 0, "fn": 0, "tp": 0,
            "accuracy": float("nan"), "precision": float("nan"),
            "sensitivity": float("nan"), "specificity": float("nan"),
            "npv": float("nan"), "f1": float("nan"),
            "roc_auc": float("nan"), "pr_auc": float("nan"),
            "brier": float("nan"), "ece": float("nan"), "mean_entropy": float("nan"),
        }

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else float("nan")

    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return {
        "count": int(len(y_true)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "npv": npv,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob),
        "mean_entropy": float(np.mean(compute_predictive_entropy(y_prob, normalize=True))),
    }


def bootstrap_metric_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Stratified bootstrap 95% confidence intervals for key clinical metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    keys = ("accuracy", "precision", "sensitivity", "specificity", "f1", "roc_auc", "pr_auc")

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {k: (float("nan"), float("nan")) for k in keys}

    rng = np.random.default_rng(seed)
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        m = compute_classification_metrics(y_true[idx], y_prob[idx], threshold=threshold)
        for k in keys:
            samples[k].append(m[k])

    return {
        k: (float(np.nanpercentile(samples[k], 2.5)), float(np.nanpercentile(samples[k], 97.5)))
        for k in keys
    }


def mcnemar_exact_pvalue(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Exact two-sided McNemar test comparing paired binary classifiers on the same test set."""
    y_true = np.asarray(y_true, dtype=np.int64)
    a_ok = np.asarray(pred_a, dtype=np.int64) == y_true
    b_ok = np.asarray(pred_b, dtype=np.int64) == y_true
    n01 = int(np.sum((~a_ok) & b_ok))
    n10 = int(np.sum(a_ok & (~b_ok)))
    if (n01 + n10) == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n=n01 + n10, p=0.5, alternative="two-sided").pvalue)