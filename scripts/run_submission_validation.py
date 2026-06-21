from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triagegeist.competition import (
    cross_fit_probability_calibration,
    cross_validate_oof,
    labels_from_proba,
    tune_high_acuity_threshold,
    tune_pediatric_threshold,
)
from triagegeist.config import TARGET_COLUMN
from triagegeist.data import load_triage_dataset
from triagegeist.evaluation import attach_predictions, classification_report_frame, summarize_metrics
from triagegeist.fairness import group_safety_metrics
from triagegeist.safety import apply_safety_overrides


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce the final judge-facing NHAMCS validation artifacts.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "processed" / "nhamcs2021_triage.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "submission_validation_final",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_triage_dataset(args.data, use_demo=False)
    (
        cv_scores,
        oof,
        raw_proba,
        high_threshold,
        pediatric_threshold,
        _,
        _,
        _,
    ) = cross_validate_oof(
        data,
        model_name="catboost",
        target=TARGET_COLUMN,
        n_splits=3,
        random_state=42,
        metric="macro_f1",
        tune_threshold=True,
        tune_pediatric=True,
        calibrate_proba=False,
        cv_strategy="stratified",
        feature_set="pruned",
        text_profile="simple",
    )

    y_true = data[TARGET_COLUMN].astype(int)
    model_pred = oof["oof_predicted_acuity"].astype(int).to_numpy()
    model_metrics = summarize_metrics(y_true, model_pred)
    hybrid_pred, safety_audit = apply_safety_overrides(data, model_pred, raw_proba)
    hybrid_metrics = summarize_metrics(y_true, hybrid_pred)

    predictions = attach_predictions(data, model_pred, raw_proba)
    predictions = pd.concat([predictions, safety_audit], axis=1)
    fairness = group_safety_metrics(predictions)
    class_report = classification_report_frame(y_true, model_pred)

    calibrated_proba, _ = cross_fit_probability_calibration(
        y_true,
        raw_proba,
        calibrator="logreg",
        n_splits=3,
        random_state=4091,
    )
    calibrated_high, _ = tune_high_acuity_threshold(y_true, calibrated_proba, metric="macro_f1")
    calibrated_pediatric, _ = tune_pediatric_threshold(
        y_true,
        calibrated_proba,
        data["age"],
        metric="macro_f1",
        high_acuity_threshold=calibrated_high,
    )
    calibrated_pred = labels_from_proba(
        calibrated_proba,
        calibrated_high,
        pediatric_high_acuity_threshold=calibrated_pediatric,
        age=data["age"],
    )
    calibrated_metrics = summarize_metrics(y_true, calibrated_pred)

    calibration_ablation = pd.DataFrame(
        [
            {
                "variant": "Uncalibrated CatBoost (submission default)",
                "high_acuity_threshold": high_threshold,
                "pediatric_threshold": pediatric_threshold,
                **model_metrics,
            },
            {
                "variant": "Cross-fitted logistic calibration",
                "high_acuity_threshold": calibrated_high,
                "pediatric_threshold": calibrated_pediatric,
                **calibrated_metrics,
            },
        ]
    )
    model_vs_hybrid = pd.DataFrame(
        [
            {"variant": "model", **model_metrics},
            {"variant": "hybrid_safety_rules", **hybrid_metrics},
        ]
    )

    compact_columns = [
        "age",
        "age_group",
        "sex",
        "race_ethnicity",
        "arrival_mode",
        "insurance_type",
        "chief_complaint",
        TARGET_COLUMN,
        "predicted_acuity",
        "p_high_acuity",
        "model_confidence",
        "undertriage_flag",
        "safety_override_applied",
        "safety_rule_names",
        "hybrid_predicted_acuity",
    ]
    predictions[[column for column in compact_columns if column in predictions.columns]].to_csv(
        output_dir / "oof_predictions.csv",
        index=False,
    )
    cv_scores.to_csv(output_dir / "cv_scores.csv", index=False)
    class_report.to_csv(output_dir / "classification_report.csv")
    fairness.to_csv(output_dir / "fairness_slices.csv", index=False)
    calibration_ablation.to_csv(output_dir / "calibration_ablation.csv", index=False)
    model_vs_hybrid.to_csv(output_dir / "model_vs_hybrid.csv", index=False)

    summary = {
        "data_rows": len(data),
        "model": "catboost",
        "feature_set": "pruned",
        "text_profile": "simple",
        "cv_folds": 3,
        "high_acuity_threshold": high_threshold,
        "pediatric_high_acuity_threshold": pediatric_threshold,
        **model_metrics,
        "hybrid_high_acuity_recall": hybrid_metrics["high_acuity_recall"],
        "hybrid_undertriage_rate": hybrid_metrics["undertriage_rate"],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
