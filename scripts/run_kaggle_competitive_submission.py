from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the hidden-LB-safe Triagegeist Kaggle submission pipeline. "
            "Defaults target the public notebook baseline: plain LightGBM, "
            "manual keyword features, and argmax predictions."
        )
    )
    parser.add_argument("--train-data", default=str(ROOT / "data" / "raw" / "train.csv"))
    parser.add_argument("--test-data", default=str(ROOT / "data" / "raw" / "test.csv"))
    parser.add_argument("--chief-complaints", default=str(ROOT / "data" / "raw" / "chief_complaints.csv"))
    parser.add_argument("--patient-history", default=str(ROOT / "data" / "raw" / "patient_history.csv"))
    parser.add_argument("--submission-path", default=str(ROOT / "reports" / "submission_kaggle_competitive.csv"))
    parser.add_argument("--model", choices=["lgbm", "catboost", "weighted_blend"], default="lgbm")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=1)
    parser.add_argument("--seed-ensemble", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bias-search-iterations", type=int, default=500)
    parser.add_argument("--min-high-acuity-recall", type=float, default=0.985)
    parser.add_argument("--include-proba", action="store_true")
    parser.add_argument("--apply-safety-overrides", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_pipeline.py"),
        "--train-data",
        args.train_data,
        "--test-data",
        args.test_data,
        "--chief-complaints",
        args.chief_complaints,
        "--test-chief-complaints",
        args.chief_complaints,
        "--patient-history",
        args.patient_history,
        "--id-column",
        "patient_id",
        "--submission-target-column",
        "triage_acuity",
        "--submission-path",
        args.submission_path,
        "--model",
        args.model,
        "--feature-set",
        "stable",
        "--text-profile",
        "sparse",
        "--cv-strategy",
        "group_complaint",
        "--cv-folds",
        str(args.cv_folds),
        "--cv-repeats",
        str(args.cv_repeats),
        "--seed-ensemble",
        str(args.seed_ensemble),
        "--metric",
        "qwk",
        "--calibrate-proba",
        "--calibrator",
        "logreg",
        "--tune-high-acuity-threshold",
        "--tune-pediatric-threshold",
        "--tune-class-biases",
        "--tune-ordinal-smoothing",
        "--bias-search-iterations",
        str(args.bias_search_iterations),
        "--min-high-acuity-recall",
        str(args.min_high_acuity_recall),
        "--seed",
        str(args.seed),
    ]
    if args.include_proba:
        command.append("--include-submission-proba")
    if args.apply_safety_overrides:
        command.append("--apply-safety-to-submission")

    print("[Kaggle] Running competitive hidden-LB-safe submission pipeline", flush=True)
    print("[Kaggle] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    print(f"[Kaggle] Submission written to {args.submission_path}", flush=True)


if __name__ == "__main__":
    main()
