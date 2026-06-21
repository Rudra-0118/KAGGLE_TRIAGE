from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triagegeist.competition import (
    apply_class_biases,
    labels_from_proba,
    smooth_ordinal_proba,
    tune_class_biases,
    tune_ordinal_smoothing,
)
from triagegeist.config import TARGET_COLUMN
from triagegeist.data import load_triage_dataset
from triagegeist.evaluation import quadratic_weighted_kappa
from triagegeist.features import normalize_complaint_text


CLASSES = np.arange(1, 6)


@dataclass
class CandidateResult:
    name: str
    qwk: float
    delta: float
    kept: bool
    details: dict[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leaderboard-only optimizer: OOF error analysis, QWK postprocessing, and keep/reject reports."
    )
    parser.add_argument("--train-data", default=str(ROOT / "data" / "raw" / "train.csv"))
    parser.add_argument("--chief-complaints", default=str(ROOT / "data" / "raw" / "chief_complaints.csv"))
    parser.add_argument("--patient-history", default=str(ROOT / "data" / "raw" / "patient_history.csv"))
    parser.add_argument("--oof", default=str(ROOT / "reports" / "oof_predictions.csv"))
    parser.add_argument("--output-dir", default=str(ROOT / "reports" / "leaderboard_optimizer"))
    parser.add_argument("--target-column", default=TARGET_COLUMN)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-min-counts", default="1,2,3,5")
    parser.add_argument("--memory-min-purities", default="0.90,0.95,0.985,1.0")
    parser.add_argument("--bias-iterations", type=int, default=1200)
    parser.add_argument("--max-segment-values", type=int, default=30)
    parser.add_argument("--write-best-oof", action="store_true")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def qwk_loss_frame(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    rows = []
    for true_label, pred_label in zip(y_true, y_pred):
        rows.append(
            {
                "true": int(true_label),
                "pred": int(pred_label),
                "abs_error": int(abs(true_label - pred_label)),
                "qwk_weight": float(((true_label - pred_label) ** 2) / 16.0),
            }
        )
    return pd.DataFrame(rows)


def write_confusion_reports(oof: pd.DataFrame, output_dir: Path, target: str) -> None:
    y_true = oof[target].astype(int).to_numpy()
    y_pred = oof["oof_predicted_acuity"].astype(int).to_numpy()
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES])
    cm_df.to_csv(output_dir / "confusion_matrix_counts.csv")
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    pd.DataFrame(norm, index=cm_df.index, columns=cm_df.columns).to_csv(output_dir / "confusion_matrix_row_normalized.csv")

    pair_rows = []
    for true_label in CLASSES:
        mask = y_true == true_label
        support = int(mask.sum())
        correct = int(((y_pred == true_label) & mask).sum())
        pair_rows.append(
            {
                "class": int(true_label),
                "support": support,
                "recall": correct / max(support, 1),
                "most_common_wrong_prediction": int(pd.Series(y_pred[mask & (y_pred != true_label)]).mode().iloc[0])
                if np.any(mask & (y_pred != true_label))
                else None,
                "error_rate": 1.0 - correct / max(support, 1),
            }
        )
    pd.DataFrame(pair_rows).to_csv(output_dir / "class_error_report.csv", index=False)

    losses = qwk_loss_frame(y_true, y_pred)
    pair_loss = (
        losses.groupby(["true", "pred"])
        .agg(n=("abs_error", "size"), mean_abs_error=("abs_error", "mean"), qwk_weight_sum=("qwk_weight", "sum"))
        .reset_index()
        .sort_values(["qwk_weight_sum", "n"], ascending=False)
    )
    pair_loss[pair_loss["true"] != pair_loss["pred"]].to_csv(output_dir / "confused_class_pairs_by_qwk_loss.csv", index=False)


def segment_loss(
    oof: pd.DataFrame,
    output_dir: Path,
    target: str,
    max_segment_values: int,
) -> None:
    y_true = oof[target].astype(int).to_numpy()
    y_pred = oof["oof_predicted_acuity"].astype(int).to_numpy()
    abs_error = np.abs(y_true - y_pred)
    qwk_weight = ((y_true - y_pred) ** 2) / 16.0
    work = oof.copy()
    work["_abs_error"] = abs_error
    work["_qwk_weight"] = qwk_weight
    work["_correct"] = (y_true == y_pred).astype(int)

    numeric_bins = {
        "age": [-1, 17, 39, 64, 79, 150],
        "heart_rate": [-np.inf, 50, 90, 110, 130, np.inf],
        "respiratory_rate": [-np.inf, 12, 20, 24, 30, np.inf],
        "oxygen_saturation": [-np.inf, 88, 92, 95, 98, np.inf],
        "systolic_bp": [-np.inf, 90, 100, 120, 160, np.inf],
        "temperature_c": [-np.inf, 35.5, 37.5, 38.5, 39.5, np.inf],
        "pain_score": [-np.inf, 0, 3, 6, 8, 10],
        "news2_score": [-np.inf, 0, 2, 4, 6, np.inf],
    }
    for column, bins in numeric_bins.items():
        if column in work.columns:
            work[f"{column}_bin"] = pd.cut(pd.to_numeric(work[column], errors="coerce"), bins=bins, include_lowest=True).astype(str)

    segment_columns = [
        "age_group",
        "arrival_mode",
        "chief_complaint_system",
        "insurance_type",
        "language",
        "sex",
        "site_id",
        *[f"{column}_bin" for column in numeric_bins if f"{column}_bin" in work.columns],
    ]
    rows = []
    for column in segment_columns:
        if column not in work.columns:
            continue
        values = work[column].fillna("__missing__").astype(str)
        top_values = values.value_counts().head(max_segment_values).index
        for value in top_values:
            mask = values == value
            if mask.sum() < 30:
                continue
            rows.append(
                {
                    "segment": column,
                    "value": value,
                    "n": int(mask.sum()),
                    "qwk": quadratic_weighted_kappa(work.loc[mask, target], work.loc[mask, "oof_predicted_acuity"].to_numpy()),
                    "accuracy": float(work.loc[mask, "_correct"].mean()),
                    "mean_abs_error": float(work.loc[mask, "_abs_error"].mean()),
                    "qwk_weight_sum": float(work.loc[mask, "_qwk_weight"].sum()),
                    "high_error_rate": float((work.loc[mask, "_abs_error"] >= 2).mean()),
                }
            )
    pd.DataFrame(rows).sort_values(["qwk_weight_sum", "mean_abs_error"], ascending=False).to_csv(
        output_dir / "highest_loss_segments.csv", index=False
    )


def load_oof(path: Path, target: str) -> pd.DataFrame:
    oof = pd.read_csv(path)
    if target not in oof.columns and TARGET_COLUMN in oof.columns:
        target = TARGET_COLUMN
    required = {target, "oof_predicted_acuity", *[f"oof_p_acuity_{i}" for i in CLASSES]}
    missing = sorted(required.difference(oof.columns))
    if missing:
        raise ValueError(f"OOF file is missing required columns: {', '.join(missing)}")
    return oof


def oof_proba(oof: pd.DataFrame) -> np.ndarray:
    return oof[[f"oof_p_acuity_{i}" for i in CLASSES]].to_numpy(dtype=float)


def evaluate_probability_postprocessing(oof: pd.DataFrame, output_dir: Path, target: str, bias_iterations: int) -> list[CandidateResult]:
    y_true = oof[target].astype(int).to_numpy()
    proba = oof_proba(oof)
    baseline_pred = oof["oof_predicted_acuity"].astype(int).to_numpy()
    baseline_qwk = quadratic_weighted_kappa(y_true, baseline_pred)
    results: list[CandidateResult] = []

    smoothing, smoothing_score = tune_ordinal_smoothing(y_true, proba, metric="qwk", high_acuity_threshold=1.01)
    smoothed = smooth_ordinal_proba(proba, smoothing)
    smoothed_pred = smoothed.argmax(axis=1) + 1
    results.append(
        CandidateResult(
            "ordinal_smoothing_argmax",
            float(quadratic_weighted_kappa(y_true, smoothed_pred)),
            float(quadratic_weighted_kappa(y_true, smoothed_pred) - baseline_qwk),
            quadratic_weighted_kappa(y_true, smoothed_pred) > baseline_qwk,
            {"smoothing": smoothing, "internal_score": smoothing_score},
        )
    )

    biases, _ = tune_class_biases(
        y_true,
        smoothed,
        metric="qwk",
        high_acuity_threshold=1.01,
        random_state=2026,
        n_iter=bias_iterations,
    )
    biased_pred = labels_from_proba(smoothed, high_acuity_threshold=1.01, class_biases=biases)
    results.append(
        CandidateResult(
            "ordinal_smoothing_plus_class_bias",
            float(quadratic_weighted_kappa(y_true, biased_pred)),
            float(quadratic_weighted_kappa(y_true, biased_pred) - baseline_qwk),
            quadratic_weighted_kappa(y_true, biased_pred) > baseline_qwk,
            {"smoothing": smoothing, "class_biases": [float(x) for x in biases]},
        )
    )

    pd.DataFrame([r.__dict__ for r in results]).to_csv(output_dir / "postprocessing_candidates.csv", index=False)
    return results


def complaint_memory_oof(
    train_df: pd.DataFrame,
    oof: pd.DataFrame,
    target: str,
    n_splits: int,
    seed: int,
    min_count: int,
    min_purity: float,
    group_cv: bool,
) -> np.ndarray:
    y = train_df[target].astype(int).reset_index(drop=True)
    keys = normalize_complaint_text(train_df["chief_complaint"]).reset_index(drop=True)
    pred = oof["oof_predicted_acuity"].astype(int).to_numpy().copy()
    if group_cv:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(train_df, y, groups=keys)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(train_df, y)
    for train_idx, valid_idx in split_iter:
        fold = pd.DataFrame({"key": keys.iloc[train_idx].to_numpy(), "target": y.iloc[train_idx].to_numpy()})
        stats = (
            fold.groupby("key")["target"]
            .agg(
                n="count",
                mode=lambda values: int(values.mode().iloc[0]),
                purity=lambda values: float(values.value_counts(normalize=True).iloc[0]),
            )
            .reset_index()
        )
        mapping = stats[(stats["n"] >= min_count) & (stats["purity"] >= min_purity)].set_index("key")["mode"]
        memory_pred = keys.iloc[valid_idx].map(mapping)
        use_memory = memory_pred.notna().to_numpy()
        pred[np.asarray(valid_idx)[use_memory]] = memory_pred[use_memory].astype(int).to_numpy()
    return pred


def evaluate_complaint_memory(
    train_df: pd.DataFrame,
    oof: pd.DataFrame,
    output_dir: Path,
    target: str,
    n_splits: int,
    seed: int,
    min_counts: list[int],
    min_purities: list[float],
) -> list[CandidateResult]:
    y_true = train_df[target].astype(int).to_numpy()
    baseline_qwk = quadratic_weighted_kappa(y_true, oof["oof_predicted_acuity"].astype(int).to_numpy())
    rows = []
    best_pred = None
    best_row = None
    for group_cv in [False, True]:
        for min_count in min_counts:
            for min_purity in min_purities:
                pred = complaint_memory_oof(
                    train_df,
                    oof,
                    target,
                    n_splits=n_splits,
                    seed=seed,
                    min_count=min_count,
                    min_purity=min_purity,
                    group_cv=group_cv,
                )
                qwk = quadratic_weighted_kappa(y_true, pred)
                row = {
                    "name": "complaint_memory_group_cv" if group_cv else "complaint_memory_stratified_cv",
                    "min_count": min_count,
                    "min_purity": min_purity,
                    "qwk": qwk,
                    "delta": qwk - baseline_qwk,
                    "kept": qwk > baseline_qwk,
                }
                rows.append(row)
                if best_row is None or qwk > best_row["qwk"]:
                    best_row = row
                    best_pred = pred
    result_df = pd.DataFrame(rows).sort_values(["qwk", "min_purity", "min_count"], ascending=[False, False, True])
    result_df.to_csv(output_dir / "complaint_memory_oof_candidates.csv", index=False)
    if best_pred is not None:
        pd.DataFrame({"patient_id": train_df.get("patient_id", pd.Series(np.arange(len(best_pred)))), "pred": best_pred}).to_csv(
            output_dir / "best_complaint_memory_oof_predictions.csv", index=False
        )
    if best_row is None:
        return []
    return [
        CandidateResult(
            name=str(best_row["name"]),
            qwk=float(best_row["qwk"]),
            delta=float(best_row["delta"]),
            kept=bool(best_row["kept"]),
            details={
                "min_count": int(best_row["min_count"]),
                "min_purity": float(best_row["min_purity"]),
                "cv": "group_complaint" if "group" in str(best_row["name"]) else "stratified",
            },
        )
    ]


def compare_cv_strategies(train_df: pd.DataFrame, output_dir: Path, target: str, n_splits: int, seed: int) -> None:
    y = train_df[target].astype(int).reset_index(drop=True)
    keys = normalize_complaint_text(train_df["chief_complaint"]).reset_index(drop=True)
    rows = []
    for name, splitter, groups in [
        ("stratified", StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), None),
        ("group_complaint", StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed), keys),
    ]:
        for fold, split in enumerate(splitter.split(train_df, y, groups=groups) if groups is not None else splitter.split(train_df, y), start=1):
            train_idx, valid_idx = split
            train_keys = set(keys.iloc[train_idx])
            valid_keys = keys.iloc[valid_idx]
            rows.append(
                {
                    "cv_strategy": name,
                    "fold": fold,
                    "valid_rows": len(valid_idx),
                    "valid_unique_complaints": int(valid_keys.nunique()),
                    "valid_rows_seen_complaint_in_train": float(valid_keys.isin(train_keys).mean()),
                    "valid_unique_seen_complaint_in_train": float(pd.Series(valid_keys.unique()).isin(train_keys).mean()),
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "cv_leakage_audit.csv", index=False)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    train_df = load_triage_dataset(
        args.train_data,
        complaints_path=args.chief_complaints,
        history_path=args.patient_history,
        use_demo=False,
    )
    target = args.target_column
    if target not in train_df.columns and TARGET_COLUMN in train_df.columns:
        target = TARGET_COLUMN
    oof = load_oof(Path(args.oof), target)
    if len(oof) != len(train_df):
        raise ValueError(f"OOF rows ({len(oof)}) do not match train rows ({len(train_df)}).")

    baseline_pred = oof["oof_predicted_acuity"].astype(int).to_numpy()
    y_true = train_df[target].astype(int).to_numpy()
    baseline_qwk = quadratic_weighted_kappa(y_true, baseline_pred)

    write_confusion_reports(oof, output_dir, target)
    segment_loss(oof, output_dir, target, args.max_segment_values)
    compare_cv_strategies(train_df, output_dir, target, args.cv_folds, args.seed)

    candidates: list[CandidateResult] = []
    candidates.extend(evaluate_probability_postprocessing(oof, output_dir, target, args.bias_iterations))
    candidates.extend(
        evaluate_complaint_memory(
            train_df,
            oof,
            output_dir,
            target,
            args.cv_folds,
            args.seed,
            [int(x) for x in args.memory_min_counts.split(",") if x.strip()],
            [float(x) for x in args.memory_min_purities.split(",") if x.strip()],
        )
    )

    best = max(candidates, key=lambda row: row.qwk) if candidates else None
    summary = {
        "baseline_qwk": float(baseline_qwk),
        "best_candidate": None if best is None else best.name,
        "best_qwk": None if best is None else float(best.qwk),
        "best_delta": None if best is None else float(best.delta),
        "kept": False if best is None else bool(best.kept),
        "candidate_count": len(candidates),
    }
    (output_dir / "leaderboard_optimizer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "name": item.name,
                "qwk": item.qwk,
                "delta": item.delta,
                "kept": item.kept,
                "details": json.dumps(item.details, sort_keys=True),
            }
            for item in sorted(candidates, key=lambda row: row.qwk, reverse=True)
        ]
    ).to_csv(output_dir / "candidate_summary.csv", index=False)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
