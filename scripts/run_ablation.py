from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from triagegeist.config import TARGET_COLUMN
from triagegeist.competition import cross_validate_oof
from triagegeist.data import audit_feature_leakage, load_triage_dataset, validate_required_columns
from triagegeist.modeling import FEATURE_COLUMNS
from triagegeist.reporting import ensure_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NHAMCS/Kaggle model ablations.")
    parser.add_argument("--train-data", required=True, help="Training CSV or SPSS .sav path.")
    parser.add_argument("--chief-complaints", default=None, help="Optional linked chief complaints CSV.")
    parser.add_argument("--patient-history", default=None, help="Optional linked patient history CSV.")
    parser.add_argument("--target", default=TARGET_COLUMN, help="Target column name.")
    parser.add_argument("--models", default="baseline,lgbm,xgb,catboost,stack", help="Comma-separated models to evaluate.")
    parser.add_argument("--feature-set", choices=["full", "pruned", "stable"], default="full")
    parser.add_argument("--text-profile", choices=["full", "simple", "sparse", "none"], default="full")
    parser.add_argument("--cv-folds", type=int, default=3, help="Stratified OOF folds.")
    parser.add_argument("--metric", default="macro_f1", help="Metric used for threshold tuning.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--stack-meta", choices=["logreg", "ridge"], default="logreg")
    parser.add_argument("--tune-high-acuity-threshold", action="store_true")
    parser.add_argument("--tune-pediatric-threshold", action="store_true")
    parser.add_argument("--calibrate-proba", action="store_true")
    parser.add_argument("--calibrator", choices=["logreg", "isotonic"], default="logreg")
    parser.add_argument("--tune-class-biases", action="store_true")
    parser.add_argument("--bias-search-iterations", type=int, default=650)
    parser.add_argument("--min-high-acuity-recall", type=float, default=0.0)
    parser.add_argument("--output", default=str(ROOT / "reports" / "ablation_results.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs(ROOT / "reports")
    df = load_triage_dataset(
        args.train_data,
        complaints_path=args.chief_complaints,
        history_path=args.patient_history,
        use_demo=False,
    )
    validate_required_columns(df, target=args.target)
    if args.target != TARGET_COLUMN:
        df = df.rename(columns={args.target: TARGET_COLUMN})
    audit_feature_leakage(df, FEATURE_COLUMNS, strict=True)

    rows = []
    for model_name in [model.strip() for model in args.models.split(",") if model.strip()]:
        print(f"Running ablation: {model_name}")
        cv_scores, _, _, high_threshold, pediatric_threshold, _, class_biases, ordinal_smoothing = cross_validate_oof(
            df,
            model_name=model_name,
            target=TARGET_COLUMN,
            n_splits=args.cv_folds,
            random_state=args.seed,
            metric=args.metric,
            tune_threshold=args.tune_high_acuity_threshold,
            tune_pediatric=args.tune_pediatric_threshold,
            calibrate_proba=args.calibrate_proba,
            calibrator=args.calibrator,
            stack_meta=args.stack_meta,
            tune_biases=args.tune_class_biases,
            bias_search_iterations=args.bias_search_iterations,
            feature_set=args.feature_set,
            text_profile=args.text_profile,
            min_high_acuity_recall=args.min_high_acuity_recall,
        )
        oof_row = cv_scores[cv_scores["fold"].astype(str) == "OOF"].iloc[0].to_dict()
        oof_row["model"] = model_name
        oof_row["cv_folds"] = args.cv_folds
        oof_row["stack_meta"] = args.stack_meta if model_name == "stack" else ""
        oof_row["high_acuity_threshold"] = high_threshold
        oof_row["pediatric_high_acuity_threshold"] = pediatric_threshold
        oof_row["calibrated_proba"] = args.calibrate_proba
        oof_row["calibrator"] = args.calibrator if args.calibrate_proba else ""
        oof_row["feature_set"] = args.feature_set
        oof_row["text_profile"] = args.text_profile
        oof_row["ordinal_smoothing"] = ordinal_smoothing
        oof_row["class_biases"] = "" if class_biases is None else ",".join(f"{value:.6f}" for value in class_biases)
        rows.append(oof_row)

    output = pd.DataFrame(rows)
    columns = ["model"] + [column for column in output.columns if column != "model"]
    output = output[columns]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Wrote {output_path}")
    print(output.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
