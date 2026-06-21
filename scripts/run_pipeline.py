from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triagegeist.config import HIGH_ACUITY_ALERT_THRESHOLD, TARGET_COLUMN
from triagegeist.competition import (
    CalibratedProbabilityEnsemble,
    StackedProbabilityEnsemble,
    WeightedProbabilityEnsemble,
    cross_validate_oof,
    fit_seed_ensemble,
    predict_seed_ensemble,
    save_submission,
)
from triagegeist.data import (
    adversarial_validation_report,
    audit_feature_leakage,
    high_purity_feature_audit,
    load_triage_dataset,
    validate_feature_columns,
    validate_required_columns,
)
from triagegeist.evaluation import attach_predictions, classification_report_frame, confusion_matrix_frame, summarize_metrics
from triagegeist.fairness import group_safety_metrics
from triagegeist.modeling import (
    split_train_test,
)
from triagegeist.modeling import FEATURE_COLUMNS
from triagegeist.reporting import (
    ensure_dirs,
    plot_confusion_matrix,
    plot_normalized_confusion_matrix,
    plot_calibration_curve,
    plot_group_recall,
    plot_permutation_importance,
    plot_risk_trajectories,
    plot_safety_override_summary,
    plot_severity_distributions,
    plot_uncertainty_dashboard,
    save_model,
    write_visualization_summary,
    write_shap_explainability,
    write_error_analysis,
    write_markdown_report,
    write_leakage_audit,
)
from triagegeist.safety import apply_safety_overrides


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Triagegeist ED triage modeling pipeline.")
    parser.add_argument("--input", type=str, default=None, help="Optional single CSV dataset path.")
    parser.add_argument("--train-data", type=str, default=None, help="Structured train CSV with vitals, demographics, and triage score.")
    parser.add_argument("--chief-complaints", type=str, default=None, help="Optional CSV with chief complaint or symptom text.")
    parser.add_argument("--test-chief-complaints", type=str, default=None, help="Optional chief complaint CSV to merge into test data.")
    parser.add_argument("--patient-history", type=str, default=None, help="Optional CSV with comorbidity/history flags.")
    parser.add_argument("--test-data", type=str, default=None, help="Optional inference-only test CSV for Kaggle-style submission.")
    parser.add_argument("--target", type=str, default=TARGET_COLUMN, help="Target column name.")
    parser.add_argument("--demo", action="store_true", help="Use generated demo data.")
    parser.add_argument("--n-rows", type=int, default=8000, help="Rows for demo data.")
    parser.add_argument("--model", choices=["ensemble", "stack", "weighted_blend", "catboost", "lgbm", "xgb", "baseline"], default="ensemble", help="Model family.")
    parser.add_argument("--feature-set", choices=["full", "pruned", "stable"], default="full", help="Use stable for a smaller hidden-LB-safe clinical feature set.")
    parser.add_argument("--text-profile", choices=["full", "simple", "sparse", "none"], default="full", help="Use sparse to disable embeddings and prune low-support n-grams; use none for text-leakage stress tests.")
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified CV folds for OOF validation. Use 0 to skip CV.")
    parser.add_argument("--cv-repeats", type=int, default=1, help="Repeat stratified CV and average OOF probabilities for more stable leaderboard estimates.")
    parser.add_argument(
        "--cv-strategy",
        choices=["stratified", "group_complaint"],
        default="stratified",
        help="Use group_complaint to validate robustness to unseen normalized complaint templates.",
    )
    parser.add_argument(
        "--metric",
        choices=["macro_f1", "weighted_f1", "accuracy", "high_acuity_recall", "undertriage_safe_score", "qwk"],
        default="macro_f1",
        help="Competition metric to optimize/report.",
    )
    parser.add_argument("--seed-ensemble", type=int, default=1, help="Number of final full-data models to average at inference.")
    parser.add_argument("--stack-meta", choices=["logreg", "ridge"], default="logreg", help="Meta learner for --model stack.")
    parser.add_argument("--tune-high-acuity-threshold", action="store_true", help="Tune the high-acuity alert threshold on OOF predictions for the chosen metric.")
    parser.add_argument("--tune-pediatric-threshold", action="store_true", help="Tune a separate high-acuity threshold for patients younger than 18.")
    parser.add_argument("--calibrate-proba", action="store_true", help="Fit a logistic probability calibrator on OOF probabilities.")
    parser.add_argument("--calibrator", choices=["logreg", "isotonic"], default="logreg", help="Probability calibration method used with --calibrate-proba.")
    parser.add_argument("--tune-class-biases", action="store_true", help="Tune per-class probability biases on OOF predictions for the selected metric.")
    parser.add_argument("--ordinal-smoothing", type=float, default=0.0, help="Fixed adjacent-class probability smoothing for ordinal ESI predictions.")
    parser.add_argument("--tune-ordinal-smoothing", action="store_true", help="Tune adjacent-class probability smoothing on OOF predictions.")
    parser.add_argument("--min-high-acuity-recall", type=float, default=0.0, help="Minimum OOF high-acuity recall allowed during threshold tuning.")
    parser.add_argument("--bias-search-iterations", type=int, default=650, help="Random search iterations for --tune-class-biases.")
    parser.add_argument("--blend-search-iterations", type=int, default=1200, help="Dirichlet/random search iterations for OOF-optimized weighted_blend model.")
    parser.add_argument("--submission-path", type=str, default=str(ROOT / "reports" / "submission.csv"), help="Output CSV for test-data predictions.")
    parser.add_argument("--id-column", type=str, default=None, help="Optional ID column to carry into the submission.")
    parser.add_argument("--submission-target-column", type=str, default=TARGET_COLUMN, help="Prediction column name in the submission CSV.")
    parser.add_argument("--include-submission-proba", action="store_true", help="Include p_acuity_* probability columns in the submission CSV.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--drop-suspicious-features", action="store_true", help="Drop high-purity memorization features before training.")
    parser.add_argument("--suspicious-purity-threshold", type=float, default=0.98, help="P95 target purity threshold for suspicious feature audit.")
    parser.add_argument("--suspicious-min-coverage", type=float, default=0.20, help="Minimum row coverage for suspicious feature audit.")
    parser.add_argument("--disable-safety-overrides", action="store_true", help="Skip deterministic safety overrides during validation/reporting.")
    parser.add_argument("--apply-safety-to-submission", action="store_true", help="Apply deterministic safety overrides to test predictions before writing submission.")
    return parser.parse_args()


def log_step(message: str) -> None:
    print(f"[Triagegeist] {message}", flush=True)


def write_fold_stability(cv_scores: pd.DataFrame, path: Path) -> pd.DataFrame:
    fold_scores = cv_scores[cv_scores["fold"].astype(str) != "OOF"].copy()
    numeric_columns = [
        "competition_score",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "quadratic_weighted_kappa",
        "high_acuity_recall",
        "undertriage_rate",
        "undertriage_safe_score",
        "ece",
        "multiclass_brier",
        "high_acuity_brier",
    ]
    rows = []
    for column in numeric_columns:
        if column not in fold_scores.columns:
            continue
        values = pd.to_numeric(fold_scores[column], errors="coerce").dropna()
        if values.empty:
            continue
        rows.append(
            {
                "metric": column,
                "mean": values.mean(),
                "std": values.std(ddof=0),
                "min": values.min(),
                "max": values.max(),
                "range": values.max() - values.min(),
                "cv_percent": 100 * values.std(ddof=0) / max(abs(values.mean()), 1e-12),
            }
        )
    stability = pd.DataFrame(rows)
    stability.to_csv(path, index=False)
    return stability


def main() -> None:
    args = parse_args()
    log_step("Starting pipeline")
    ensure_dirs(ROOT / "data" / "processed", ROOT / "models", ROOT / "reports" / "figures")

    train_path = args.train_data or args.input
    log_step("Loading dataset")
    df = load_triage_dataset(
        train_path,
        complaints_path=args.chief_complaints,
        history_path=args.patient_history,
        use_demo=args.demo or train_path is None,
        n_rows=args.n_rows,
        random_state=args.seed,
    )
    log_step(f"Loaded {len(df):,} rows and {len(df.columns):,} columns")
    validate_required_columns(df, target=args.target)
    log_step("Running leakage audit")
    leakage_audit = audit_feature_leakage(df, FEATURE_COLUMNS, strict=True)
    log_step("Running high-purity feature audit")
    purity_audit = high_purity_feature_audit(
        df,
        FEATURE_COLUMNS,
        target=args.target if args.target in df.columns else TARGET_COLUMN,
        suspicious_purity=args.suspicious_purity_threshold,
        min_coverage=args.suspicious_min_coverage,
    )
    purity_audit.to_csv(ROOT / "reports" / "high_purity_feature_audit.csv", index=False)
    dropped_suspicious_features = []
    if args.drop_suspicious_features and not purity_audit.empty:
        dropped_suspicious_features = purity_audit.loc[purity_audit["suspicious"], "feature"].tolist()
        if dropped_suspicious_features:
            log_step("Dropping suspicious high-purity features: " + ", ".join(dropped_suspicious_features))
            for column in dropped_suspicious_features:
                if column in df.columns:
                    df[column] = "" if df[column].dtype == "object" else pd.NA
    if args.target != TARGET_COLUMN:
        df = df.rename(columns={args.target: TARGET_COLUMN})

    if args.demo or train_path is None:
        data_source = "Synthetic demo data generated locally for reproducible development. Replace with a cited public ED dataset for final Kaggle submission."
        df.to_csv(ROOT / "data" / "processed" / "demo_triage.csv", index=False)
    else:
        parts = [f"train data: {train_path}"]
        if args.chief_complaints:
            parts.append(f"chief complaints: {args.chief_complaints}")
        if args.patient_history:
            parts.append(f"patient history: {args.patient_history}")
        if str(train_path).lower().endswith(".sav") and "ed2021" in str(train_path).lower():
            data_source = (
                "REAL NHAMCS ED 2021 SPSS data from "
                + str(train_path)
                + ". Target is IMMEDR mapped to acuity 1-5; downstream fields are blocked from model features."
            )
        else:
            data_source = "User-provided datasets (" + "; ".join(parts) + "). Confirm access terms and citation before submission."

    if args.cv_folds and args.cv_folds >= 2:
        log_step(f"Running {args.cv_folds}-fold OOF validation with model={args.model}")
        (
            cv_scores,
            oof_predictions,
            oof_proba,
            high_acuity_threshold,
            pediatric_high_acuity_threshold,
            fitted_calibrator,
            class_biases,
            ordinal_smoothing,
        ) = cross_validate_oof(
            df,
            model_name=args.model,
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
            cv_repeats=args.cv_repeats,
            blend_search_iterations=args.blend_search_iterations,
            cv_strategy=args.cv_strategy,
            feature_set=args.feature_set,
            text_profile=args.text_profile,
            ordinal_smoothing=args.ordinal_smoothing,
            tune_ordinal_smoothing_flag=args.tune_ordinal_smoothing,
            min_high_acuity_recall=args.min_high_acuity_recall,
        )
        cv_scores.to_csv(ROOT / "reports" / "cv_scores.csv", index=False)
        write_fold_stability(cv_scores, ROOT / "reports" / "fold_stability.csv")
        oof_predictions.to_csv(ROOT / "reports" / "oof_predictions.csv", index=False)
        y_true = df[TARGET_COLUMN].astype(int)
        y_pred = oof_predictions["oof_predicted_acuity"].to_numpy()
        y_proba = oof_proba
        evaluation_df = df
    else:
        log_step(f"Running train/test holdout with model={args.model}")
        train_df, test_df = split_train_test(df, target=TARGET_COLUMN, random_state=args.seed)
        high_acuity_threshold = HIGH_ACUITY_ALERT_THRESHOLD
        pediatric_high_acuity_threshold = None
        fitted_calibrator = None
        class_biases = None
        ordinal_smoothing = args.ordinal_smoothing
        pipelines = fit_seed_ensemble(
            train_df,
            model_name=args.model,
            target=TARGET_COLUMN,
            base_seed=args.seed,
            n_seeds=args.seed_ensemble,
            n_splits=max(args.cv_folds, 2),
            stack_meta=args.stack_meta,
            metric=args.metric,
            blend_search_iterations=args.blend_search_iterations,
            cv_strategy=args.cv_strategy,
            feature_set=args.feature_set,
            text_profile=args.text_profile,
        )
        y_true = test_df[TARGET_COLUMN].astype(int)
        y_pred, y_proba = predict_seed_ensemble(
            pipelines,
            test_df,
            high_acuity_threshold=high_acuity_threshold,
            pediatric_high_acuity_threshold=pediatric_high_acuity_threshold,
            class_biases=class_biases,
            ordinal_smoothing=ordinal_smoothing,
        )
        evaluation_df = test_df

    if args.disable_safety_overrides:
        log_step("Skipping deterministic safety overrides")
        safety_audit = pd.DataFrame(index=evaluation_df.index)
        safety_audit["safety_override_applied"] = False
        safety_audit["safety_rule_names"] = ""
        safety_audit["safety_rule_target"] = pd.NA
        safety_audit["ml_predicted_acuity_before_rules"] = y_pred
        safety_audit["hybrid_predicted_acuity"] = y_pred
    else:
        log_step("Applying escalation-only safety rules")
        y_pred, safety_audit = apply_safety_overrides(evaluation_df, y_pred, y_proba)
    log_step("Summarizing metrics and fairness slices")
    metrics = summarize_metrics(y_true, y_pred)
    class_report = classification_report_frame(y_true, y_pred)
    cm = confusion_matrix_frame(y_true, y_pred)
    predictions = attach_predictions(evaluation_df, y_pred, y_proba)
    predictions = pd.concat([predictions, safety_audit], axis=1)
    fairness_df = group_safety_metrics(predictions)

    log_step("Fitting final full-data model artifact")
    final_pipelines = fit_seed_ensemble(
        df,
        model_name=args.model,
        target=TARGET_COLUMN,
        base_seed=args.seed,
        n_seeds=max(args.seed_ensemble, 1),
        n_splits=max(args.cv_folds, 2),
        stack_meta=args.stack_meta,
        metric=args.metric,
        blend_search_iterations=args.blend_search_iterations,
        cv_strategy=args.cv_strategy,
        feature_set=args.feature_set,
        text_profile=args.text_profile,
    )
    if fitted_calibrator is not None:
        final_pipelines = [CalibratedProbabilityEnsemble(final_pipelines, fitted_calibrator)]
    predictions.to_csv(ROOT / "reports" / "test_predictions.csv", index=False)
    fairness_df.to_csv(ROOT / "reports" / "fairness_slices.csv", index=False)
    save_model(final_pipelines[0] if len(final_pipelines) == 1 else final_pipelines, ROOT / "models" / "triagegeist_pipeline.joblib")

    if args.test_data:
        log_step("Generating inference-only submission")
        test_data = load_triage_dataset(
            args.test_data,
            complaints_path=args.test_chief_complaints or args.chief_complaints,
            history_path=args.patient_history,
            use_demo=False,
        )
        adversarial_report = adversarial_validation_report(
            df,
            test_data,
            FEATURE_COLUMNS,
            random_state=args.seed,
        )
        adversarial_report.to_csv(ROOT / "reports" / "adversarial_validation.csv", index=False)
        if dropped_suspicious_features:
            for column in dropped_suspicious_features:
                if column in test_data.columns:
                    test_data[column] = "" if test_data[column].dtype == "object" else pd.NA
        if TARGET_COLUMN in test_data.columns:
            test_data = test_data.drop(columns=[TARGET_COLUMN])
        validate_feature_columns(test_data)
        test_pred, test_proba = predict_seed_ensemble(
            final_pipelines,
            test_data,
            high_acuity_threshold=high_acuity_threshold,
            pediatric_high_acuity_threshold=pediatric_high_acuity_threshold,
            class_biases=class_biases,
            ordinal_smoothing=ordinal_smoothing,
        )
        if args.apply_safety_to_submission:
            log_step("Applying safety overrides to submission predictions")
            test_pred, _ = apply_safety_overrides(test_data, test_pred, test_proba)
        save_submission(
            test_data,
            test_pred,
            test_proba,
            args.submission_path,
            id_column=args.id_column,
            target=args.submission_target_column,
            include_proba=args.include_submission_proba,
        )

    figure_paths = {
        "Confusion matrix heatmap": ROOT / "reports" / "figures" / "confusion_matrix.png",
        "Normalized confusion matrix heatmap": ROOT / "reports" / "figures" / "confusion_matrix_normalized.png",
        "High-acuity recall by group": ROOT / "reports" / "figures" / "high_acuity_recall_by_group.png",
        "Calibration plot": ROOT / "reports" / "figures" / "calibration_curve.png",
        "Severity distributions": ROOT / "reports" / "figures" / "severity_distributions.png",
        "Risk trajectories": ROOT / "reports" / "figures" / "risk_trajectories.png",
        "Permutation feature importance": ROOT / "reports" / "figures" / "feature_importance.png",
        "SHAP feature impact": ROOT / "reports" / "figures" / "shap_summary.png",
        "SHAP beeswarm": ROOT / "reports" / "figures" / "shap_beeswarm.png",
        "Uncertainty and review triggers": ROOT / "reports" / "figures" / "uncertainty_dashboard.png",
        "Safety rule trigger summary": ROOT / "reports" / "figures" / "safety_override_summary.png",
    }
    log_step("Generating plots and explainability artifacts")
    plot_confusion_matrix(cm, figure_paths["Confusion matrix heatmap"])
    plot_normalized_confusion_matrix(cm, figure_paths["Normalized confusion matrix heatmap"])
    plot_group_recall(fairness_df, figure_paths["High-acuity recall by group"])
    plot_calibration_curve(predictions, figure_paths["Calibration plot"])
    plot_severity_distributions(predictions, figure_paths["Severity distributions"])
    plot_risk_trajectories(predictions, figure_paths["Risk trajectories"])
    plot_uncertainty_dashboard(predictions, figure_paths["Uncertainty and review triggers"])
    plot_safety_override_summary(predictions, figure_paths["Safety rule trigger summary"])
    explain_pipeline = final_pipelines[0]
    if isinstance(explain_pipeline, CalibratedProbabilityEnsemble):
        explain_pipeline = explain_pipeline.base_pipelines[0]
    if isinstance(explain_pipeline, StackedProbabilityEnsemble):
        explain_pipeline = explain_pipeline.base_pipelines[0]
    if isinstance(explain_pipeline, WeightedProbabilityEnsemble):
        explain_pipeline = explain_pipeline.base_pipelines[0]
    importance = plot_permutation_importance(explain_pipeline, evaluation_df, figure_paths["Permutation feature importance"])
    importance.to_csv(ROOT / "reports" / "feature_importance.csv", index=False)
    shap_importance = write_shap_explainability(explain_pipeline, evaluation_df, ROOT / "reports" / "figures")
    error_analysis = write_error_analysis(predictions, ROOT / "reports")
    write_leakage_audit(leakage_audit, ROOT / "reports" / "leakage_audit.md")
    write_visualization_summary(ROOT / "reports" / "visualization_suite.md", figure_paths)
    write_markdown_report(
        ROOT / "reports" / "triagegeist_report.md",
        metrics,
        class_report,
        fairness_df,
        data_source,
        shap_importance=shap_importance,
        error_analysis=error_analysis,
        leakage_audit=leakage_audit,
        visualization_summary_path=ROOT / "reports" / "visualization_suite.md",
    )

    log_step("Pipeline complete")
    for key, value in metrics.items():
        print(f"{key}: {value:.3f}")
    if args.cv_folds and args.cv_folds >= 2:
        print(f"CV scores: {ROOT / 'reports' / 'cv_scores.csv'}")
        if args.tune_high_acuity_threshold:
            print(f"OOF-tuned high-acuity threshold: {high_acuity_threshold:.2f}")
        if pediatric_high_acuity_threshold is not None:
            print(f"OOF-tuned pediatric high-acuity threshold: {pediatric_high_acuity_threshold:.2f}")
        if class_biases is not None:
            print("OOF-tuned class biases: " + ", ".join(f"{value:.4f}" for value in class_biases))
        if args.tune_ordinal_smoothing or ordinal_smoothing:
            print(f"OOF ordinal smoothing: {ordinal_smoothing:.2f}")
    if args.test_data:
        print(f"Submission: {Path(args.submission_path)}")
    print(f"Report: {ROOT / 'reports' / 'triagegeist_report.md'}")


if __name__ == "__main__":
    main()
