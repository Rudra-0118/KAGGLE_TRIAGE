from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


ABLATIONS = [
    {
        "name": "lgbm_stable_sparse_group_logreg_smooth",
        "args": [
            "--model",
            "lgbm",
            "--feature-set",
            "stable",
            "--text-profile",
            "sparse",
            "--cv-strategy",
            "group_complaint",
            "--calibrate-proba",
            "--calibrator",
            "logreg",
            "--tune-high-acuity-threshold",
            "--tune-pediatric-threshold",
            "--tune-class-biases",
            "--tune-ordinal-smoothing",
            "--metric",
            "qwk",
        ],
    },
    {
        "name": "catboost_stable_sparse_group_logreg_smooth",
        "args": [
            "--model",
            "catboost",
            "--feature-set",
            "stable",
            "--text-profile",
            "sparse",
            "--cv-strategy",
            "group_complaint",
            "--calibrate-proba",
            "--calibrator",
            "logreg",
            "--tune-high-acuity-threshold",
            "--tune-pediatric-threshold",
            "--tune-class-biases",
            "--tune-ordinal-smoothing",
            "--metric",
            "qwk",
        ],
    },
    {
        "name": "weighted_blend_stable_sparse_group_logreg_smooth",
        "args": [
            "--model",
            "weighted_blend",
            "--feature-set",
            "stable",
            "--text-profile",
            "sparse",
            "--cv-strategy",
            "group_complaint",
            "--calibrate-proba",
            "--calibrator",
            "logreg",
            "--tune-high-acuity-threshold",
            "--tune-pediatric-threshold",
            "--tune-class-biases",
            "--tune-ordinal-smoothing",
            "--metric",
            "qwk",
        ],
    },
    {
        "name": "lgbm_full_stratified_logreg",
        "args": [
            "--model",
            "lgbm",
            "--feature-set",
            "full",
            "--text-profile",
            "full",
            "--cv-strategy",
            "stratified",
            "--calibrate-proba",
            "--calibrator",
            "logreg",
            "--tune-high-acuity-threshold",
            "--tune-class-biases",
            "--metric",
            "qwk",
        ],
    },
    {
        "name": "lgbm_pruned_simple_group_logreg",
        "args": [
            "--model",
            "lgbm",
            "--feature-set",
            "pruned",
            "--text-profile",
            "simple",
            "--cv-strategy",
            "group_complaint",
            "--calibrate-proba",
            "--calibrator",
            "logreg",
            "--tune-high-acuity-threshold",
            "--tune-class-biases",
            "--metric",
            "qwk",
        ],
    },
    {
        "name": "lgbm_pruned_simple_group_isotonic_smooth",
        "args": [
            "--model",
            "lgbm",
            "--feature-set",
            "pruned",
            "--text-profile",
            "simple",
            "--cv-strategy",
            "group_complaint",
            "--calibrate-proba",
            "--calibrator",
            "isotonic",
            "--tune-high-acuity-threshold",
            "--tune-class-biases",
            "--tune-ordinal-smoothing",
            "--metric",
            "qwk",
        ],
    },
    {
        "name": "lgbm_pruned_simple_group_isotonic_smooth_no_safety",
        "args": [
            "--model",
            "lgbm",
            "--feature-set",
            "pruned",
            "--text-profile",
            "simple",
            "--cv-strategy",
            "group_complaint",
            "--calibrate-proba",
            "--calibrator",
            "isotonic",
            "--tune-high-acuity-threshold",
            "--tune-class-biases",
            "--tune-ordinal-smoothing",
            "--metric",
            "qwk",
            "--disable-safety-overrides",
        ],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run leaderboard robustness ablations.")
    parser.add_argument("--train-data", default=str(ROOT / "data" / "raw" / "train.csv"))
    parser.add_argument("--chief-complaints", default=str(ROOT / "data" / "raw" / "chief_complaints.csv"))
    parser.add_argument("--patient-history", default=str(ROOT / "data" / "raw" / "patient_history.csv"))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--bias-search-iterations", type=int, default=300)
    parser.add_argument("--min-high-acuity-recall", type=float, default=0.985)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", nargs="*", default=None, help="Optional ablation names to run.")
    return parser.parse_args()


def read_oof_summary() -> dict[str, object]:
    scores_path = ROOT / "reports" / "cv_scores.csv"
    stability_path = ROOT / "reports" / "fold_stability.csv"
    scores = pd.read_csv(scores_path)
    oof = scores[scores["fold"].astype(str) == "OOF"].iloc[-1].to_dict()
    summary = {
        "competition_score": oof.get("competition_score"),
        "accuracy": oof.get("accuracy"),
        "macro_f1": oof.get("macro_f1"),
        "weighted_f1": oof.get("weighted_f1"),
        "quadratic_weighted_kappa": oof.get("quadratic_weighted_kappa"),
        "high_acuity_recall": oof.get("high_acuity_recall"),
        "undertriage_rate": oof.get("undertriage_rate"),
        "high_acuity_threshold": oof.get("high_acuity_threshold"),
        "ordinal_smoothing": oof.get("ordinal_smoothing"),
        "class_biases": oof.get("class_biases"),
        "ece": oof.get("ece"),
        "multiclass_brier": oof.get("multiclass_brier"),
        "high_acuity_brier": oof.get("high_acuity_brier"),
    }
    if stability_path.exists():
        stability = pd.read_csv(stability_path)
        qwk = stability[stability["metric"] == "quadratic_weighted_kappa"]
        macro = stability[stability["metric"] == "macro_f1"]
        if not qwk.empty:
            summary["qwk_std"] = qwk.iloc[0]["std"]
            summary["qwk_range"] = qwk.iloc[0]["range"]
        if not macro.empty:
            summary["macro_f1_std"] = macro.iloc[0]["std"]
            summary["macro_f1_range"] = macro.iloc[0]["range"]
        ece = stability[stability["metric"] == "ece"]
        if not ece.empty:
            summary["ece_std"] = ece.iloc[0]["std"]
    return summary


def main() -> None:
    args = parse_args()
    selected = {name for name in args.only} if args.only else None
    rows = []
    for ablation in ABLATIONS:
        if selected and ablation["name"] not in selected:
            continue
        print(f"[Ablation] Running {ablation['name']}", flush=True)
        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_pipeline.py"),
            "--train-data",
            args.train_data,
            "--chief-complaints",
            args.chief_complaints,
            "--patient-history",
            args.patient_history,
            "--cv-folds",
            str(args.cv_folds),
            "--bias-search-iterations",
            str(args.bias_search_iterations),
            "--min-high-acuity-recall",
            str(args.min_high_acuity_recall),
            "--seed",
            str(args.seed),
            *ablation["args"],
        ]
        subprocess.run(command, cwd=ROOT, check=True)
        row = {"ablation": ablation["name"], **read_oof_summary()}
        rows.append(row)
        pd.DataFrame(rows).to_csv(ROOT / "reports" / "robust_ablation_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
