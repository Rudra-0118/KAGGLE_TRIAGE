from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triagegeist.competition import cross_validate_oof
from triagegeist.config import TARGET_COLUMN
from triagegeist.data import audit_feature_leakage, load_triage_dataset, validate_required_columns
from triagegeist.modeling import FEATURE_COLUMNS
from triagegeist.reporting import ensure_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep leaderboard-oriented OOF configurations.")
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--chief-complaints", default=None)
    parser.add_argument("--patient-history", default=None)
    parser.add_argument("--target", default=TARGET_COLUMN)
    parser.add_argument("--models", default="catboost,lgbm,xgb,stack")
    parser.add_argument("--metrics", default="macro_f1,qwk,weighted_f1")
    parser.add_argument("--feature-sets", default="stable,pruned")
    parser.add_argument("--text-profiles", default="sparse,simple,none")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bias-search-iterations", type=int, default=650)
    parser.add_argument("--min-high-acuity-recall", type=float, default=0.0)
    parser.add_argument("--output", default=str(ROOT / "reports" / "leaderboard_sweep.csv"))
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
    for feature_set in [item.strip() for item in args.feature_sets.split(",") if item.strip()]:
        for text_profile in [item.strip() for item in args.text_profiles.split(",") if item.strip()]:
            for model_name in [item.strip() for item in args.models.split(",") if item.strip()]:
                for metric in [item.strip() for item in args.metrics.split(",") if item.strip()]:
                    for calibrator in ["none", "logreg", "isotonic"]:
                        for tune_biases in [False, True]:
                            calibrate = calibrator != "none"
                            print(
                                "Sweep "
                                f"feature_set={feature_set} text={text_profile} model={model_name} "
                                f"metric={metric} calibrator={calibrator} tune_biases={tune_biases}",
                                flush=True,
                            )
                            cv_scores, _, _, high_threshold, pediatric_threshold, _, class_biases, ordinal_smoothing = cross_validate_oof(
                                df,
                                model_name=model_name,
                                target=TARGET_COLUMN,
                                n_splits=args.cv_folds,
                                random_state=args.seed,
                                metric=metric,
                                tune_threshold=True,
                                tune_pediatric=True,
                                calibrate_proba=calibrate,
                                calibrator="logreg" if calibrator == "none" else calibrator,
                                tune_biases=tune_biases,
                                bias_search_iterations=args.bias_search_iterations,
                                feature_set=feature_set,
                                text_profile=text_profile,
                                tune_ordinal_smoothing_flag=(metric == "qwk"),
                                min_high_acuity_recall=args.min_high_acuity_recall,
                            )
                            oof_row = cv_scores[cv_scores["fold"].astype(str) == "OOF"].iloc[0].to_dict()
                            oof_row.update(
                                {
                                    "model": model_name,
                                    "feature_set": feature_set,
                                    "text_profile": text_profile,
                                    "optimized_metric": metric,
                                    "cv_folds": args.cv_folds,
                                    "calibrated_proba": calibrate,
                                    "calibrator": calibrator,
                                    "tuned_class_biases": tune_biases,
                                    "high_acuity_threshold": high_threshold,
                                    "pediatric_high_acuity_threshold": pediatric_threshold,
                                    "ordinal_smoothing": ordinal_smoothing,
                                    "class_biases": ""
                                    if class_biases is None
                                    else ",".join(f"{value:.6f}" for value in class_biases),
                                }
                            )
                            rows.append(oof_row)
                            pd.DataFrame(rows).to_csv(args.output, index=False)

    output = pd.DataFrame(rows)
    output = output.sort_values(["competition_score", "macro_f1"], ascending=False)
    output.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")
    print(
        output[
            [
                "model",
                "feature_set",
                "text_profile",
                "optimized_metric",
                "calibrator",
                "calibrated_proba",
                "tuned_class_biases",
                "competition_score",
                "macro_f1",
                "quadratic_weighted_kappa",
                "accuracy",
                "high_acuity_recall",
                "undertriage_rate",
            ]
        ]
        .head(12)
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
