"""Model evaluation helpers: AUC, Gini, KS, confusion matrix, calibration
and a simple 5-grade scorecard view."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def ks_statistic(y_true, y_prob) -> float:
    """Kolmogorov-Smirnov: the biggest gap between the true-positive rate and
    the false-positive rate across all thresholds. Higher = better separation."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Return the headline metrics for one model."""
    auc = roc_auc_score(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": ks_statistic(y_true, y_prob),
        "threshold": threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "recall_default": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "precision_default": float(tp / (tp + fp)) if (tp + fp) else 0.0,
    }


def calibration_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Group clients into probability bins and compare the average predicted
    PD with the real default rate in each bin. If the model is well calibrated
    the two columns should be close."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob)})
    df["bin"] = pd.cut(df["p"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    out = df.groupby("bin", observed=True).agg(
        count=("y", "size"),
        mean_predicted_pd=("p", "mean"),
        real_default_rate=("y", "mean"),
    ).reset_index()
    return out


def scorecard(y_true, y_prob, n_grades: int = 5) -> pd.DataFrame:
    """Split clients into risk grades by predicted PD (A = safest) and show
    the count and the real default rate in each grade."""
    labels = [chr(ord("A") + i) for i in range(n_grades)]
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob)})
    # Rank by PD, then cut into equal-size groups. Lowest PD -> grade A.
    df["grade"] = pd.qcut(df["p"].rank(method="first"), q=n_grades, labels=labels)
    out = df.groupby("grade", observed=True).agg(
        clients=("y", "size"),
        avg_predicted_pd=("p", "mean"),
        real_default_rate=("y", "mean"),
        defaults=("y", "sum"),
    ).reset_index()
    out["pd_range"] = df.groupby("grade", observed=True)["p"].agg(
        lambda s: f"{s.min():.3f}-{s.max():.3f}"
    ).values
    return out
