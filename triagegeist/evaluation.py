from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score

from .config import ACUITY_LABELS, HIGH_ACUITY_CLASSES, TARGET_COLUMN


def summarize_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    true_high = y_true.isin(HIGH_ACUITY_CLASSES)
    pred_high = pd.Series(y_pred, index=y_true.index).isin(HIGH_ACUITY_CLASSES)
    undertriage = true_high & ~pred_high

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "quadratic_weighted_kappa": float(quadratic_weighted_kappa(y_true, y_pred)),
        "high_acuity_recall": float(recall_score(true_high, pred_high, zero_division=0)),
        "undertriage_rate": float(undertriage.sum() / max(true_high.sum(), 1)),
        "undertriage_safe_score": float(0.75 * recall_score(true_high, pred_high, zero_division=0) + 0.25 * f1_score(y_true, y_pred, average="macro")),
    }


def calibration_metrics(y_true: pd.Series | np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    true = np.asarray(y_true, dtype=int)
    proba = np.asarray(y_proba, dtype=float)
    predicted = proba.argmax(axis=1) + 1
    confidence = proba.max(axis=1)
    correct = (predicted == true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if not mask.any():
            continue
        ece += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
    one_hot = np.zeros_like(proba)
    valid = (true >= 1) & (true <= proba.shape[1])
    one_hot[np.where(valid)[0], true[valid] - 1] = 1.0
    brier = float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))
    high_true = pd.Series(true).isin(HIGH_ACUITY_CLASSES).to_numpy().astype(float)
    high_proba = proba[:, 0] + proba[:, 1]
    high_brier = float(np.mean((high_proba - high_true) ** 2))
    return {
        "ece": ece,
        "multiclass_brier": brier,
        "high_acuity_brier": high_brier,
    }


def quadratic_weighted_kappa(y_true: pd.Series | np.ndarray, y_pred: np.ndarray, min_rating: int = 1, max_rating: int = 5) -> float:
    true = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    labels = np.arange(min_rating, max_rating + 1)
    observed = confusion_matrix(true, pred, labels=labels).astype(float)
    hist_true = np.bincount(true - min_rating, minlength=len(labels)).astype(float)
    hist_pred = np.bincount(pred - min_rating, minlength=len(labels)).astype(float)
    expected = np.outer(hist_true, hist_pred) / max(len(true), 1)
    weights = np.zeros_like(observed)
    for i in range(len(labels)):
        for j in range(len(labels)):
            weights[i, j] = ((i - j) ** 2) / ((len(labels) - 1) ** 2)
    numerator = (weights * observed).sum()
    denominator = (weights * expected).sum()
    if denominator == 0:
        return 1.0 if numerator == 0 else 0.0
    return 1.0 - numerator / denominator


def competition_score(y_true: pd.Series | np.ndarray, y_pred: np.ndarray, metric: str = "macro_f1") -> float:
    metric = metric.lower()
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if metric == "macro_f1":
        return float(f1_score(y_true, y_pred, average="macro"))
    if metric == "weighted_f1":
        return float(f1_score(y_true, y_pred, average="weighted"))
    if metric in {"qwk", "quadratic_weighted_kappa"}:
        return float(quadratic_weighted_kappa(y_true, y_pred))
    if metric == "high_acuity_recall":
        true_high = pd.Series(y_true).isin(HIGH_ACUITY_CLASSES)
        pred_high = pd.Series(y_pred).isin(HIGH_ACUITY_CLASSES)
        return float(recall_score(true_high, pred_high, zero_division=0))
    if metric == "undertriage_safe_score":
        true_high = pd.Series(y_true).isin(HIGH_ACUITY_CLASSES)
        pred_high = pd.Series(y_pred).isin(HIGH_ACUITY_CLASSES)
        return float(0.75 * recall_score(true_high, pred_high, zero_division=0) + 0.25 * f1_score(y_true, y_pred, average="macro"))
    raise ValueError(f"Unsupported competition metric: {metric}")


def classification_report_frame(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    report = classification_report(
        y_true,
        y_pred,
        labels=[1, 2, 3, 4, 5],
        target_names=[ACUITY_LABELS[i] for i in [1, 2, 3, 4, 5]],
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(report).T


def confusion_matrix_frame(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    matrix = confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 4, 5])
    labels = [f"{i}: {ACUITY_LABELS[i]}" for i in [1, 2, 3, 4, 5]]
    return pd.DataFrame(matrix, index=labels, columns=labels)


def attach_predictions(test_df: pd.DataFrame, y_pred: np.ndarray, y_proba: np.ndarray | None = None) -> pd.DataFrame:
    output = test_df.copy()
    output["predicted_acuity"] = y_pred
    output["actual_high_acuity"] = output[TARGET_COLUMN].isin(HIGH_ACUITY_CLASSES).astype(int)
    output["predicted_high_acuity"] = output["predicted_acuity"].isin(HIGH_ACUITY_CLASSES).astype(int)
    output["undertriage_flag"] = ((output["actual_high_acuity"] == 1) & (output["predicted_high_acuity"] == 0)).astype(int)
    if y_proba is not None:
        output["model_confidence"] = y_proba.max(axis=1)
        output["p_high_acuity"] = y_proba[:, 0] + y_proba[:, 1]
        clipped = np.clip(y_proba, 1e-12, 1.0)
        entropy = -(clipped * np.log(clipped)).sum(axis=1) / np.log(clipped.shape[1])
        output["prediction_entropy"] = entropy
        output["uncertainty_level"] = pd.cut(
            entropy,
            bins=[-0.01, 0.45, 0.70, 1.01],
            labels=["low", "moderate", "high"],
        ).astype("object")
        output["clinician_review_trigger"] = (
            (output["model_confidence"] < 0.45)
            | (output["prediction_entropy"] >= 0.70)
            | ((output["p_high_acuity"] >= 0.30) & (output["p_high_acuity"] <= 0.60))
        ).astype(int)
    return output
