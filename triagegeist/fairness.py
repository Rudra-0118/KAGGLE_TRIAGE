from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from .config import GROUP_COLUMNS


def group_safety_metrics(predictions: pd.DataFrame, group_columns: list[str] | None = None) -> pd.DataFrame:
    group_columns = group_columns or GROUP_COLUMNS
    rows = []
    for column in group_columns:
        if column not in predictions.columns:
            continue
        for value, group in predictions.groupby(column, dropna=False):
            if len(group) < 25:
                continue
            y_true = group["actual_high_acuity"]
            y_pred = group["predicted_high_acuity"]
            p_high = pd.to_numeric(group.get("p_high_acuity", pd.Series(index=group.index, dtype=float)), errors="coerce")
            calibration_error = np.nan
            brier_high_acuity = np.nan
            if p_high.notna().any():
                calibration_error = float((p_high.mean() - y_true.mean()))
                brier_high_acuity = float(((p_high.fillna(p_high.mean()) - y_true) ** 2).mean())
            rows.append(
                {
                    "group_column": column,
                    "group_value": str(value),
                    "n": len(group),
                    "prevalence_high_acuity": y_true.mean(),
                    "high_acuity_recall": recall_score(y_true, y_pred, zero_division=0),
                    "high_acuity_precision": precision_score(y_true, y_pred, zero_division=0),
                    "undertriage_rate": group["undertriage_flag"].sum() / max(y_true.sum(), 1),
                    "mean_confidence": group.get("model_confidence", pd.Series(index=group.index, dtype=float)).mean(),
                    "mean_p_high_acuity": p_high.mean(),
                    "calibration_error_high_acuity": calibration_error,
                    "brier_high_acuity": brier_high_acuity,
                    "selective_abstention_rate": group.get(
                        "selective_abstention_recommended",
                        pd.Series(False, index=group.index),
                    ).astype(bool).mean(),
                }
            )
    columns = [
        "group_column",
        "group_value",
        "n",
        "prevalence_high_acuity",
        "high_acuity_recall",
        "high_acuity_precision",
        "undertriage_rate",
        "mean_confidence",
        "mean_p_high_acuity",
        "calibration_error_high_acuity",
        "brier_high_acuity",
        "selective_abstention_rate",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(["group_column", "undertriage_rate"], ascending=[True, False])
