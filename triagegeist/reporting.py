from __future__ import annotations

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance

from .config import ACUITY_LABELS, HIGH_ACUITY_CLASSES, TARGET_COLUMN
from .features import add_clinical_features
from .modeling import prepare_xy


def ensure_dirs(*paths: str | Path) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def save_model(pipeline, path: str | Path) -> None:
    ensure_dirs(Path(path).parent)
    joblib.dump(pipeline, path)


def plot_confusion_matrix(cm: pd.DataFrame, output_path: str | Path) -> None:
    ensure_dirs(Path(output_path).parent)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted acuity")
    plt.ylabel("True acuity")
    plt.title("Triage Acuity Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_normalized_confusion_matrix(cm: pd.DataFrame, output_path: str | Path) -> None:
    ensure_dirs(Path(output_path).parent)
    normalized = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    plt.figure(figsize=(8, 6))
    sns.heatmap(normalized, annot=True, fmt=".1%", cmap="YlGnBu", cbar=True, vmin=0, vmax=1)
    plt.xlabel("Predicted acuity")
    plt.ylabel("True acuity")
    plt.title("Normalized Triage Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_group_recall(fairness_df: pd.DataFrame, output_path: str | Path) -> None:
    ensure_dirs(Path(output_path).parent)
    if fairness_df.empty:
        return
    plot_df = fairness_df.copy()
    plot_df["slice"] = plot_df["group_column"] + ": " + plot_df["group_value"]
    plot_df = plot_df.sort_values("high_acuity_recall").tail(24)
    plt.figure(figsize=(10, 7))
    sns.barplot(data=plot_df, y="slice", x="high_acuity_recall", hue="group_column", dodge=False)
    plt.xlim(0, 1)
    plt.xlabel("High-acuity recall")
    plt.ylabel("")
    plt.title("High-Acuity Recall by Patient Slice")
    plt.legend(loc="lower right", frameon=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_permutation_importance(pipeline, test_df: pd.DataFrame, output_path: str | Path) -> pd.DataFrame:
    ensure_dirs(Path(output_path).parent)
    x_test, y_test = prepare_xy(test_df, target=TARGET_COLUMN)
    model_name = pipeline.named_steps["model"].__class__.__name__
    zero_indexed_models = {"XGBClassifier", "LGBMClassifier", "VotingClassifier", "CatBoostClassifier"}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*", category=UserWarning)
        result = permutation_importance(
            pipeline,
            x_test,
            y_test if model_name not in zero_indexed_models else y_test - 1,
            scoring="f1_macro",
            n_repeats=5,
            random_state=42,
            n_jobs=None,
        )
    importance = pd.DataFrame(
        {
            "feature": x_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=importance.head(12), x="importance_mean", y="feature", color="#2f6f73")
    plt.xlabel("Drop in macro F1 after permutation")
    plt.ylabel("")
    plt.title("Model Reliance on Intake Features")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    return importance


def plot_calibration_curve(predictions: pd.DataFrame, output_path: str | Path, n_bins: int = 10) -> None:
    ensure_dirs(Path(output_path).parent)
    plot_df = predictions[["p_high_acuity", "actual_high_acuity"]].dropna().copy()
    if plot_df.empty:
        return
    plot_df["prob_bin"] = pd.cut(plot_df["p_high_acuity"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    calibration = (
        plot_df.groupby("prob_bin", observed=False)
        .agg(mean_predicted=("p_high_acuity", "mean"), observed_rate=("actual_high_acuity", "mean"), n=("actual_high_acuity", "size"))
        .dropna()
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})
    axes[0].plot([0, 1], [0, 1], color="#6b7280", linestyle="--", linewidth=1)
    axes[0].plot(calibration["mean_predicted"], calibration["observed_rate"], marker="o", color="#2f6f73", linewidth=2)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("Mean predicted high-acuity probability")
    axes[0].set_ylabel("Observed high-acuity rate")
    axes[0].set_title("High-Acuity Calibration")
    sns.barplot(data=calibration, x=calibration.index, y="n", color="#8fb9b6", ax=axes[1])
    axes[1].set_xlabel("Probability bin")
    axes[1].set_ylabel("Cases")
    axes[1].set_title("Calibration Bin Support")
    axes[1].set_xticks(range(len(calibration)))
    axes[1].set_xticklabels([str(interval) for interval in calibration["prob_bin"]], rotation=45, ha="right", fontsize=7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_severity_distributions(predictions: pd.DataFrame, output_path: str | Path) -> None:
    ensure_dirs(Path(output_path).parent)
    plot_df = predictions.copy()
    plot_df["true_label"] = plot_df[TARGET_COLUMN].map(ACUITY_LABELS)
    plot_df["predicted_label"] = plot_df["predicted_acuity"].map(ACUITY_LABELS)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(
        data=plot_df,
        x="p_high_acuity",
        hue="true_label",
        bins=30,
        stat="density",
        common_norm=False,
        element="step",
        fill=False,
        ax=axes[0],
    )
    axes[0].set_xlabel("Predicted high-acuity probability")
    axes[0].set_title("Risk Distribution by True Acuity")

    counts = plot_df.melt(value_vars=[TARGET_COLUMN, "predicted_acuity"], var_name="source", value_name="acuity_value").assign(
        label=lambda frame: frame["acuity_value"].map(ACUITY_LABELS)
    )
    counts["source"] = counts["source"].map({TARGET_COLUMN: "True", "predicted_acuity": "Predicted"})
    sns.countplot(data=counts, x="label", hue="source", order=[ACUITY_LABELS[i] for i in [1, 2, 3, 4, 5]], ax=axes[1])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Cases")
    axes[1].set_title("Severity Distribution: True vs Predicted")
    axes[1].tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_risk_trajectories(predictions: pd.DataFrame, output_path: str | Path) -> None:
    ensure_dirs(Path(output_path).parent)
    if "arrival_datetime" not in predictions.columns:
        return
    plot_df = predictions.copy()
    plot_df["arrival_datetime"] = pd.to_datetime(plot_df["arrival_datetime"], errors="coerce")
    plot_df = plot_df.dropna(subset=["arrival_datetime"])
    if plot_df.empty:
        return

    daily = (
        plot_df.set_index("arrival_datetime")
        .sort_index()
        .resample("D")
        .agg(mean_p_high=("p_high_acuity", "mean"), observed_high=("actual_high_acuity", "mean"), n=("actual_high_acuity", "size"))
        .dropna()
    )
    daily["rolling_p_high"] = daily["mean_p_high"].rolling(14, min_periods=3).mean()
    daily["rolling_observed_high"] = daily["observed_high"].rolling(14, min_periods=3).mean()

    by_hour = plot_df.assign(hour=plot_df["arrival_datetime"].dt.hour).groupby("hour", as_index=False).agg(
        mean_p_high=("p_high_acuity", "mean"),
        observed_high=("actual_high_acuity", "mean"),
        n=("actual_high_acuity", "size"),
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    axes[0].plot(daily.index, daily["rolling_p_high"], color="#2f6f73", label="Predicted high-acuity risk")
    axes[0].plot(daily.index, daily["rolling_observed_high"], color="#9a3412", label="Observed high-acuity rate")
    axes[0].set_ylabel("14-day rolling rate")
    axes[0].set_title("Risk Trajectory Over Calendar Time")
    axes[0].legend(frameon=False)

    sns.lineplot(data=by_hour, x="hour", y="mean_p_high", marker="o", color="#2f6f73", ax=axes[1], label="Predicted risk")
    sns.lineplot(data=by_hour, x="hour", y="observed_high", marker="o", color="#9a3412", ax=axes[1], label="Observed high-acuity")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].set_xlabel("Arrival hour")
    axes[1].set_ylabel("Mean rate")
    axes[1].set_title("Risk Pattern by Hour of Day")
    axes[1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_uncertainty_dashboard(predictions: pd.DataFrame, output_path: str | Path) -> None:
    ensure_dirs(Path(output_path).parent)
    if "prediction_entropy" not in predictions.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(data=predictions, x="prediction_entropy", hue="actual_high_acuity", bins=30, ax=axes[0])
    axes[0].set_xlabel("Normalized prediction entropy")
    axes[0].set_title("Uncertainty Distribution")
    review = predictions.assign(
        review_status=predictions.get("clinician_review_trigger", pd.Series(0, index=predictions.index)).map(
            {0: "No review trigger", 1: "Review trigger"}
        )
    )
    sns.countplot(data=review, x="review_status", hue="actual_high_acuity", ax=axes[1])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Cases")
    axes[1].set_title("Clinician Review Triggers")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_safety_override_summary(predictions: pd.DataFrame, output_path: str | Path) -> None:
    ensure_dirs(Path(output_path).parent)
    if "safety_rule_names" not in predictions.columns:
        return
    rules = (
        predictions["safety_rule_names"]
        .fillna("")
        .str.get_dummies(sep="; ")
        .drop(columns=[""], errors="ignore")
        .sum()
        .sort_values(ascending=False)
        .head(12)
    )
    if rules.empty:
        return
    plt.figure(figsize=(9, 5))
    sns.barplot(x=rules.values, y=rules.index, color="#9a3412")
    plt.xlabel("Triggered cases")
    plt.ylabel("")
    plt.title("Escalation-Only Safety Rule Triggers")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def write_visualization_summary(output_path: str | Path, figure_paths: dict[str, str | Path]) -> None:
    output_path = Path(output_path)
    ensure_dirs(output_path.parent)
    lines = ["# Visualization Suite", ""]
    for label, path in figure_paths.items():
        lines.append(f"- {label}: `{path}`")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _transformed_feature_names(pipeline) -> np.ndarray:
    preprocessor = pipeline.named_steps["preprocess"]
    try:
        return preprocessor.get_feature_names_out()
    except Exception:
        return np.array([f"feature_{index}" for index in range(len(preprocessor.transformers_))])


def write_shap_explainability(
    pipeline,
    test_df: pd.DataFrame,
    output_dir: str | Path,
    max_rows: int = 600,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    ensure_dirs(output_dir)
    summary_path = output_dir / "shap_summary.png"
    beeswarm_path = output_dir / "shap_beeswarm.png"
    values_path = output_dir.parent / "shap_feature_importance.csv"
    note_path = output_dir.parent / "shap_explainability.md"

    try:
        import shap
    except ImportError:
        note_path.write_text(
            "SHAP explainability was requested, but the `shap` package is not installed. "
            "Install project dependencies with `pip install -r requirements.txt`, then rerun the pipeline.\n",
            encoding="utf-8",
        )
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])

    x_test, _ = prepare_xy(test_df, target=TARGET_COLUMN)
    sample = x_test.sample(n=min(max_rows, len(x_test)), random_state=42)
    featured = pipeline.named_steps["clinical_features"].transform(sample)
    transformed = pipeline.named_steps["preprocess"].transform(featured)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = _transformed_feature_names(pipeline)
    transformed_frame = pd.DataFrame(transformed, columns=feature_names)
    model = pipeline.named_steps["model"]
    explained_model_name = model.__class__.__name__
    if explained_model_name == "VotingClassifier":
        model = model.named_estimators_["lgbm"]
        explained_model_name = "VotingClassifier LightGBM member"
    try:
        explainer = shap.TreeExplainer(model)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names.*", category=UserWarning)
            shap_values = explainer.shap_values(transformed_frame)
    except Exception as exc:
        note_path.write_text(
            f"SHAP explainability was skipped because {explained_model_name} is not supported by TreeExplainer: {exc}\n",
            encoding="utf-8",
        )
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])
    if isinstance(shap_values, list):
        values = np.mean([np.abs(class_values) for class_values in shap_values], axis=0)
        beeswarm_values = np.mean([class_values for class_values in shap_values[:2]], axis=0)
    else:
        values = np.abs(shap_values)
        if values.ndim == 3:
            beeswarm_values = shap_values[:, :, :2].mean(axis=2)
            values = values.mean(axis=2)
        else:
            beeswarm_values = shap_values

    mean_abs = values.mean(axis=0)
    importance = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap",
        ascending=False,
    )
    importance.to_csv(values_path, index=False)

    plt.figure(figsize=(9, 6))
    plot_df = importance.head(20).sort_values("mean_abs_shap")
    sns.barplot(data=plot_df, x="mean_abs_shap", y="feature", color="#3b7f7a")
    plt.xlabel("Mean absolute SHAP value")
    plt.ylabel("")
    plt.title("SHAP Feature Impact")
    plt.tight_layout()
    plt.savefig(summary_path, dpi=180, bbox_inches="tight")
    plt.close()

    try:
        shap.summary_plot(beeswarm_values, transformed_frame, feature_names=feature_names, max_display=20, show=False, plot_type="dot")
        plt.title("SHAP Beeswarm: High-Acuity Signal Drivers")
        plt.tight_layout()
        plt.savefig(beeswarm_path, dpi=180, bbox_inches="tight")
        plt.close()
    except Exception:
        beeswarm_df = pd.DataFrame(beeswarm_values, columns=feature_names)
        top_features = importance.head(18)["feature"].tolist()
        long_df = beeswarm_df[top_features].melt(var_name="feature", value_name="shap_value")
        plt.figure(figsize=(9, 6))
        sns.stripplot(data=long_df, x="shap_value", y="feature", order=top_features, size=2, alpha=0.35, color="#2f6f73")
        plt.axvline(0, color="#6b7280", linewidth=1)
        plt.xlabel("SHAP value")
        plt.ylabel("")
        plt.title("SHAP Beeswarm: High-Acuity Signal Drivers")
        plt.tight_layout()
        plt.savefig(beeswarm_path, dpi=180, bbox_inches="tight")
        plt.close()

    note_path.write_text(
        f"SHAP explainability generated from {explained_model_name} on a held-out test sample. "
        f"Summary plot: `{summary_path}`. Beeswarm plot: `{beeswarm_path}`. Feature scores: `{values_path}`.\n",
        encoding="utf-8",
    )
    return importance


def _top_counts(series: pd.Series, limit: int = 8) -> str:
    counts = series.astype("object").fillna("Missing").astype(str).value_counts().head(limit)
    if counts.empty:
        return "No cases."
    return "\n".join(f"- {index}: {value}" for index, value in counts.items())


def _median_table(df: pd.DataFrame, columns: list[str]) -> str:
    available = [column for column in columns if column in df.columns]
    if not available or df.empty:
        return "No eligible cases."
    medians = df[available].median(numeric_only=True).round(2).sort_values(ascending=False)
    return "\n".join(f"- {column}: {value}" for column, value in medians.items())


def _failure_reasons(row: pd.Series) -> str:
    reasons = []
    if row.get("model_confidence", 0) >= 0.70:
        reasons.append("high-confidence wrong prediction")
    if row.get("p_high_acuity", 1) < 0.35:
        reasons.append("very low high-acuity probability")
    elif row.get("p_high_acuity", 1) < 0.50:
        reasons.append("near-threshold high-acuity probability")
    if row.get("vital_instability_score", 0) < 2.0:
        reasons.append("weak vital instability signal")
    if row.get("ontology_high_risk_score", 0) <= 0:
        reasons.append("no high-risk ontology trigger")
    if row.get("ontology_low_acuity_flag", 0) == 1:
        reasons.append("low-acuity wording present")
    missing_vitals = [
        column
        for column in ["heart_rate", "respiratory_rate", "oxygen_saturation", "systolic_bp", "temperature_c"]
        if pd.isna(row.get(column))
    ]
    if missing_vitals:
        reasons.append("missing vitals: " + ", ".join(missing_vitals))
    return "; ".join(reasons) if reasons else "model assigned lower risk despite available signals"


def write_error_analysis(predictions: pd.DataFrame, output_dir: str | Path) -> dict[str, str | int | float]:
    output_dir = Path(output_dir)
    ensure_dirs(output_dir)

    enriched = add_clinical_features(predictions)
    false_negatives = enriched[
        enriched[TARGET_COLUMN].isin(HIGH_ACUITY_CLASSES) & ~enriched["predicted_acuity"].isin(HIGH_ACUITY_CLASSES)
    ].copy()
    critical_missed = enriched[(enriched[TARGET_COLUMN] == 1) & (enriched["predicted_acuity"] > 2)].copy()
    severe_downgrades = enriched[
        enriched[TARGET_COLUMN].isin(HIGH_ACUITY_CLASSES) & (enriched["predicted_acuity"] >= 4)
    ].copy()

    for frame in [false_negatives, critical_missed, severe_downgrades]:
        if not frame.empty:
            frame["failure_reason"] = frame.apply(_failure_reasons, axis=1)

    false_negative_path = output_dir / "false_negative_undertriage_cases.csv"
    critical_path = output_dir / "critical_missed_cases.csv"
    severe_path = output_dir / "severe_downgrade_cases.csv"
    summary_path = output_dir / "error_analysis.md"

    case_columns = [
        column
        for column in [
            TARGET_COLUMN,
            "predicted_acuity",
            "p_high_acuity",
            "model_confidence",
            "failure_reason",
            "chief_complaint",
            "age",
            "sex",
            "race_ethnicity",
            "arrival_mode",
            "pain_score",
            "heart_rate",
            "respiratory_rate",
            "oxygen_saturation",
            "systolic_bp",
            "temperature_c",
            "vital_instability_score",
            "ontology_high_risk_score",
            "hybrid_text_risk_score",
            "news2_like_score",
            "qsofa_like_score",
            "sirs_like_score",
        ]
        if column in enriched.columns
    ]
    false_negatives[case_columns].to_csv(false_negative_path, index=False)
    critical_missed[case_columns].to_csv(critical_path, index=False)
    severe_downgrades[case_columns].to_csv(severe_path, index=False)

    confusing_pairs = (
        false_negatives.groupby([TARGET_COLUMN, "predicted_acuity"])
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
    )
    confusing_pairs_md = confusing_pairs.to_markdown(index=False) if not confusing_pairs.empty else "No high-acuity false negatives."

    reason_counts = false_negatives.get("failure_reason", pd.Series(dtype=str)).str.get_dummies(sep="; ").sum().sort_values(ascending=False)
    reason_lines = "\n".join(f"- {reason}: {int(count)}" for reason, count in reason_counts.items()) if not reason_counts.empty else "No high-acuity false negatives."

    vital_columns = [
        "age",
        "pain_score",
        "heart_rate",
        "respiratory_rate",
        "oxygen_saturation",
        "systolic_bp",
        "temperature_c",
        "vital_instability_score",
        "news2_like_score",
        "qsofa_like_score",
        "hybrid_text_risk_score",
    ]
    total_high = max(int(enriched[TARGET_COLUMN].isin(HIGH_ACUITY_CLASSES).sum()), 1)
    false_negative_rate = len(false_negatives) / total_high
    critical_miss_rate = len(critical_missed) / max(int((enriched[TARGET_COLUMN] == 1).sum()), 1)

    summary = f"""# Error Analysis: Dangerous False Negatives

## Scope

This analysis focuses on under-triage: true high-acuity patients whose predicted acuity was lower risk. These are the most dangerous misses because they could delay care escalation.

## Counts

- High-acuity false negatives: {len(false_negatives)}
- High-acuity false-negative rate: {false_negative_rate:.3f}
- Critical/resuscitation missed as lower acuity: {len(critical_missed)}
- Critical miss rate: {critical_miss_rate:.3f}
- Severe downgrades, true high acuity predicted acuity 4-5: {len(severe_downgrades)}

## Confusing True/Predicted Pairs

{confusing_pairs_md}

## Common Failure Reasons

{reason_lines}

## Chief Complaint Patterns In False Negatives

{_top_counts(false_negatives.get("chief_complaint", pd.Series(dtype=str)))}

## Patient Slices With False Negatives

Sex:
{_top_counts(false_negatives.get("sex", pd.Series(dtype=str)))}

Race/ethnicity:
{_top_counts(false_negatives.get("race_ethnicity", pd.Series(dtype=str)))}

Arrival mode:
{_top_counts(false_negatives.get("arrival_mode", pd.Series(dtype=str)))}

## Median Physiology In False Negatives

{_median_table(false_negatives, vital_columns)}

## Interpretation

Most false negatives are cases where the ensemble assigns a lower-risk class despite partial high-risk evidence. The most suspicious patterns are low or borderline `p_high_acuity`, weak ontology activation, low-acuity wording that competes with abnormal vitals, and physiologic profiles that are abnormal but not extreme enough to dominate the probability blend.

## Output Files

- `{false_negative_path}`
- `{critical_path}`
- `{severe_path}`
"""
    summary_path.write_text(summary, encoding="utf-8")

    return {
        "summary_path": str(summary_path),
        "false_negative_path": str(false_negative_path),
        "critical_path": str(critical_path),
        "severe_path": str(severe_path),
        "false_negatives": len(false_negatives),
        "false_negative_rate": false_negative_rate,
        "critical_missed": len(critical_missed),
        "critical_miss_rate": critical_miss_rate,
        "severe_downgrades": len(severe_downgrades),
    }


def write_leakage_audit(audit_df: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    ensure_dirs(output_path.parent)
    if audit_df.empty:
        content = """# Leakage Audit

No known downstream leakage columns were detected in the loaded dataset.

The model feature whitelist only includes arrival-time demographics, first vitals, chief complaint text, pre-arrival/history comorbidities, and arrival-time operational context such as waiting count, hourly arrivals, ED occupancy, and arrival timestamp. Downstream fields such as disposition, LOS, admission status, ICU transfer, procedures, interventions, labs, imaging results, and outcomes are excluded.
"""
    else:
        content = f"""# Leakage Audit

Potential downstream leakage columns were detected and audited. Columns marked `blocked_from_features` exist in the loaded data but are not part of the model feature whitelist.

{audit_df.to_markdown(index=False)}

The model feature whitelist only includes arrival-time demographics, first vitals, chief complaint text, pre-arrival/history comorbidities, and arrival-time operational context such as waiting count, hourly arrivals, ED occupancy, and arrival timestamp. Downstream fields such as disposition, LOS, admission status, ICU transfer, procedures, interventions, labs, imaging results, and outcomes are excluded.
"""
    output_path.write_text(content, encoding="utf-8")


def write_markdown_report(
    output_path: str | Path,
    metrics: dict[str, float],
    class_report: pd.DataFrame,
    fairness_df: pd.DataFrame,
    data_source: str,
    shap_importance: pd.DataFrame | None = None,
    error_analysis: dict[str, str | int | float] | None = None,
    leakage_audit: pd.DataFrame | None = None,
    visualization_summary_path: str | Path | None = None,
) -> None:
    ensure_dirs(Path(output_path).parent)
    metric_lines = "\n".join([f"- **{key}**: {value:.3f}" for key, value in metrics.items()])
    worst_slices = fairness_df.sort_values("undertriage_rate", ascending=False).head(8)
    highest_risk_slice = None
    if not worst_slices.empty:
        highest_risk_slice = worst_slices.iloc[0]
    limitation_lines = [
        f"- Macro F1 is {metrics.get('macro_f1', float('nan')):.3f}, so the model is not yet competition-strong on real ED data.",
        f"- High-acuity recall is {metrics.get('high_acuity_recall', float('nan')):.3f}; roughly {metrics.get('undertriage_rate', float('nan')):.1%} of true high-acuity cases are still under-triaged.",
    ]
    if highest_risk_slice is not None:
        limitation_lines.append(
            "- Worst eligible slice: "
            f"{highest_risk_slice['group_column']}={highest_risk_slice['group_value']} "
            f"with under-triage rate {highest_risk_slice['undertriage_rate']:.1%} "
            f"(n={int(highest_risk_slice['n'])})."
        )
    limitation_section = "\n".join(limitation_lines)
    shap_section = ""
    if shap_importance is not None and not shap_importance.empty:
        shap_section = f"""
## SHAP Explainability

Top model drivers by mean absolute SHAP value:

{shap_importance.head(12).round(4).to_markdown(index=False)}
"""
    error_section = ""
    if error_analysis:
        error_section = f"""
## Error Analysis

- High-acuity false negatives: {error_analysis["false_negatives"]}
- High-acuity false-negative rate: {error_analysis["false_negative_rate"]:.3f}
- Critical/resuscitation missed as lower acuity: {error_analysis["critical_missed"]}
- Severe downgrades to acuity 4-5: {error_analysis["severe_downgrades"]}

Detailed analysis: `{error_analysis["summary_path"]}`
"""
    leakage_section = ""
    if leakage_audit is not None:
        detected_count = len(leakage_audit)
        leakage_section = f"""
## Leakage Audit

- Potential downstream columns detected in loaded data: {detected_count}
- Status: {"clean" if detected_count == 0 else "detected columns are blocked from model features"}

Detailed audit: `reports/leakage_audit.md`
"""
    visualization_section = ""
    if visualization_summary_path is not None:
        visualization_section = f"""
## Visualization Suite

Detailed figure index: `{visualization_summary_path}`
"""
    # These sections rely on prediction-level columns, so they are summarized in
    # generated error/visualization artifacts rather than the fairness table.
    report = f"""# Triagegeist Model Report

## Data Source

{data_source}

## Safety-Focused Metrics

{metric_lines}

## Class-Level Performance

{class_report.round(3).to_markdown()}

## Highest Under-Triage Slices

{worst_slices.round(3).to_markdown(index=False) if not worst_slices.empty else "No eligible group slices found."}

## Real-World Performance Limitations

{limitation_section}

Likely reasons:

- NHAMCS is noisy survey data rather than a clean competition table; many useful clinical signals are missing, blank, categorical, or imputed.
- The target `IMMEDR` is an immediacy-to-be-seen rating, not a perfect ESI label, so it only partially matches the five-level acuity framing.
- The class distribution is imbalanced, especially for acuity 1 and acuity 5, which depresses macro F1 and makes rare-class recall unstable.
- First-vital and chief-complaint fields are sparse compared with a full ED chart, and downstream labs, imaging, disposition, admission, procedures, and final diagnoses are intentionally blocked to avoid leakage.
- Pediatric visits behave differently from adult visits; the high under-triage rate in younger patients suggests adult-oriented vital thresholds and text cues are not enough.

Current and planned fixes:

- Tune the high-acuity probability threshold on OOF predictions for the chosen leaderboard/safety metric, and report the tuned threshold with the metrics.
- Fit a probability calibrator on OOF predictions so threshold decisions are based on calibrated risk scores.
- Strengthen class weighting or sampling for acuity 1, acuity 2, and acuity 5 instead of optimizing mostly for the majority urgent/less-urgent classes.
- Pediatric threshold tuning is now available, but the NHAMCS result shows this is not enough; the next step is a true pediatric model branch using age-adjusted vital thresholds and pediatric complaint patterns.
- Prefer richer real ED extracts such as MIMIC-IV-ED when available, while keeping leakage audits strict.
{shap_section}
{error_section}
{leakage_section}
{visualization_section}

## Clinical Interpretation

The model is optimized and audited around high-acuity recall because delayed recognition of emergent patients is the most important safety risk in triage decision support. Predictions should be treated as a second-look signal for clinicians, not an autonomous triage assignment.

## Acuity Labels

{chr(10).join([f"- {key}: {value}" for key, value in ACUITY_LABELS.items()])}
"""
    Path(output_path).write_text(report, encoding="utf-8")
