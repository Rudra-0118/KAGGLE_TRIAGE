from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .config import HIGH_ACUITY_ALERT_THRESHOLD, HIGH_ACUITY_CLASSES, TARGET_COLUMN, TEXT_COLUMN
from .evaluation import calibration_metrics, competition_score, summarize_metrics
from .modeling import (
    build_baseline_pipeline,
    build_catboost_pipeline,
    build_ensemble_pipeline,
    build_lgbm_pipeline,
    build_xgb_pipeline,
    fit_pipeline,
    predict_proba_acuity,
)
from .features import normalize_complaint_text


STACK_BASE_MODELS = ["catboost", "lgbm", "xgb"]


def _cv_splits(
    df: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    random_state: int,
    cv_strategy: str = "stratified",
):
    if cv_strategy == "group_complaint" and TEXT_COLUMN in df.columns:
        groups = normalize_complaint_text(df[TEXT_COLUMN]).fillna("__missing__").astype(str)
        if groups.nunique() >= n_splits:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            return splitter.split(df, y, groups=groups)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return splitter.split(df, y)


@dataclass
class StackedProbabilityEnsemble:
    base_models: list[str]
    base_pipelines: list[object]
    meta_model: object
    scaler: StandardScaler | None = None

    def _meta_features(self, df: pd.DataFrame) -> np.ndarray:
        probabilities = [predict_proba_acuity(pipeline, df) for pipeline in self.base_pipelines]
        return np.hstack(probabilities)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        features = self._meta_features(df)
        if self.scaler is not None:
            features = self.scaler.transform(features)
        if hasattr(self.meta_model, "predict_proba"):
            return self.meta_model.predict_proba(features)
        scores = self.meta_model.decision_function(features)
        if scores.ndim == 1:
            scores = np.vstack([-scores, scores]).T
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)


@dataclass
class WeightedProbabilityEnsemble:
    base_models: list[str]
    base_pipelines: list[object]
    weights: np.ndarray

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probabilities = [predict_proba_acuity(pipeline, df) for pipeline in self.base_pipelines]
        weights = np.asarray(self.weights, dtype=float)
        weights = weights / weights.sum()
        blended = np.zeros_like(probabilities[0], dtype=float)
        for weight, proba in zip(weights, probabilities):
            blended += weight * proba
        return blended / blended.sum(axis=1, keepdims=True)


@dataclass
class ProbabilityCalibrator:
    model: object
    scaler: StandardScaler | None = None
    method: str = "logreg"

    def transform(self, y_proba: np.ndarray) -> np.ndarray:
        if self.method == "isotonic":
            calibrated_parts = [
                calibrator.predict(y_proba[:, class_index])
                for class_index, calibrator in enumerate(self.model)
            ]
            calibrated = np.vstack(calibrated_parts).T
            return calibrated / np.clip(calibrated.sum(axis=1, keepdims=True), 1e-12, None)
        features = self.scaler.transform(y_proba) if self.scaler is not None else y_proba
        if hasattr(self.model, "predict_proba"):
            calibrated = self.model.predict_proba(features)
        else:
            scores = self.model.decision_function(features)
            scores = scores - scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            calibrated = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        return calibrated / calibrated.sum(axis=1, keepdims=True)


@dataclass
class CalibratedProbabilityEnsemble:
    base_pipelines: list[object]
    calibrator: ProbabilityCalibrator

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        base_proba = average_seed_proba(self.base_pipelines, df)
        return self.calibrator.transform(base_proba)


def build_pipeline_for_model(
    model_name: str,
    random_state: int = 42,
    feature_set: str = "full",
    text_profile: str = "full",
):
    if model_name == "ensemble":
        return build_ensemble_pipeline(random_state, feature_set=feature_set, text_profile=text_profile)
    if model_name == "catboost":
        return build_catboost_pipeline(random_state, feature_set=feature_set, text_profile=text_profile)
    if model_name == "lgbm":
        return build_lgbm_pipeline(random_state, feature_set=feature_set, text_profile=text_profile)
    if model_name == "xgb":
        return build_xgb_pipeline(random_state, feature_set=feature_set, text_profile=text_profile)
    if model_name == "baseline":
        return build_baseline_pipeline(random_state, feature_set=feature_set, text_profile=text_profile)
    raise ValueError(f"Unsupported model: {model_name}")


def labels_from_proba(
    y_proba: np.ndarray,
    high_acuity_threshold: float = HIGH_ACUITY_ALERT_THRESHOLD,
    pediatric_high_acuity_threshold: float | None = None,
    age: pd.Series | np.ndarray | None = None,
    class_biases: np.ndarray | list[float] | None = None,
) -> np.ndarray:
    adjusted_proba = apply_class_biases(y_proba, class_biases)
    labels = np.argmax(adjusted_proba, axis=1).astype(int) + 1
    p_high = y_proba[:, 0] + y_proba[:, 1]
    thresholds = np.full(len(labels), high_acuity_threshold, dtype=float)
    if pediatric_high_acuity_threshold is not None and age is not None:
        age_values = pd.to_numeric(pd.Series(age), errors="coerce")
        thresholds[age_values.fillna(999).to_numpy() < 18] = pediatric_high_acuity_threshold
    labels[(labels > 2) & (p_high >= thresholds)] = 2
    return labels


def apply_class_biases(y_proba: np.ndarray, class_biases: np.ndarray | list[float] | None = None) -> np.ndarray:
    if class_biases is None:
        return y_proba
    biases = np.asarray(class_biases, dtype=float)
    if biases.shape != (y_proba.shape[1],):
        raise ValueError(f"class_biases must have shape ({y_proba.shape[1]},), got {biases.shape}")
    log_proba = np.log(np.clip(y_proba, 1e-12, 1.0)) + biases.reshape(1, -1)
    log_proba = log_proba - log_proba.max(axis=1, keepdims=True)
    adjusted = np.exp(log_proba)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def smooth_ordinal_proba(y_proba: np.ndarray, smoothing: float = 0.0) -> np.ndarray:
    smoothing = float(np.clip(smoothing, 0.0, 0.45))
    if smoothing <= 0:
        return y_proba
    center = 1.0 - 2.0 * smoothing
    smoothed = y_proba * center
    smoothed[:, :-1] += y_proba[:, 1:] * smoothing
    smoothed[:, 1:] += y_proba[:, :-1] * smoothing
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def tune_high_acuity_threshold(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    metric: str = "macro_f1",
    thresholds: np.ndarray | None = None,
    min_high_acuity_recall: float = 0.0,
) -> tuple[float, float]:
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.20, 0.71, 0.01), 2)
    best_threshold = HIGH_ACUITY_ALERT_THRESHOLD
    best_score = -np.inf
    best_feasible_score = -np.inf
    for threshold in thresholds:
        labels = labels_from_proba(y_proba, float(threshold))
        true_high = pd.Series(y_true).isin(HIGH_ACUITY_CLASSES).to_numpy()
        pred_high = pd.Series(labels).isin(HIGH_ACUITY_CLASSES).to_numpy()
        high_recall = float((true_high & pred_high).sum() / max(true_high.sum(), 1))
        score = competition_score(y_true, labels, metric=metric)
        if high_recall >= min_high_acuity_recall and score > best_feasible_score:
            best_feasible_score = score
            best_score = score
            best_threshold = float(threshold)
    if np.isfinite(best_feasible_score):
        return best_threshold, float(best_score)
    for threshold in thresholds:
        labels = labels_from_proba(y_proba, float(threshold))
        true_high = pd.Series(y_true).isin(HIGH_ACUITY_CLASSES).to_numpy()
        pred_high = pd.Series(labels).isin(HIGH_ACUITY_CLASSES).to_numpy()
        high_recall = float((true_high & pred_high).sum() / max(true_high.sum(), 1))
        score = competition_score(y_true, labels, metric=metric) + 0.20 * high_recall
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, float(best_score)


def tune_ordinal_smoothing(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    metric: str = "qwk",
    high_acuity_threshold: float = HIGH_ACUITY_ALERT_THRESHOLD,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    grid = grid if grid is not None else np.round(np.arange(0.0, 0.31, 0.02), 2)
    best_smoothing = 0.0
    best_score = -np.inf
    for smoothing in grid:
        candidate_proba = smooth_ordinal_proba(y_proba, float(smoothing))
        candidate_pred = labels_from_proba(candidate_proba, high_acuity_threshold=high_acuity_threshold)
        score = competition_score(y_true, candidate_pred, metric=metric)
        if score > best_score:
            best_score = score
            best_smoothing = float(smoothing)
    return best_smoothing, float(best_score)


def tune_pediatric_threshold(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    age: pd.Series | np.ndarray,
    metric: str = "macro_f1",
    high_acuity_threshold: float = HIGH_ACUITY_ALERT_THRESHOLD,
    thresholds: np.ndarray | None = None,
    min_high_acuity_recall: float = 0.0,
) -> tuple[float, float]:
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.10, 0.71, 0.01), 2)
    best_threshold = high_acuity_threshold
    best_score = competition_score(
        y_true,
        labels_from_proba(y_proba, high_acuity_threshold=high_acuity_threshold, age=age),
        metric=metric,
    )
    for threshold in thresholds:
        labels = labels_from_proba(
            y_proba,
            high_acuity_threshold=high_acuity_threshold,
            pediatric_high_acuity_threshold=float(threshold),
            age=age,
        )
        age_values = pd.to_numeric(pd.Series(age), errors="coerce").fillna(999).to_numpy()
        pediatric_mask = age_values < 18
        true_high = pd.Series(y_true).isin(HIGH_ACUITY_CLASSES).to_numpy() & pediatric_mask
        pred_high = pd.Series(labels).isin(HIGH_ACUITY_CLASSES).to_numpy() & pediatric_mask
        high_recall = float((true_high & pred_high).sum() / max(true_high.sum(), 1))
        score = competition_score(y_true, labels, metric=metric)
        if high_recall < min_high_acuity_recall:
            score -= 0.05 * (min_high_acuity_recall - high_recall)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, float(best_score)


def tune_class_biases(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    metric: str = "macro_f1",
    high_acuity_threshold: float = HIGH_ACUITY_ALERT_THRESHOLD,
    pediatric_high_acuity_threshold: float | None = None,
    age: pd.Series | np.ndarray | None = None,
    random_state: int = 42,
    n_iter: int = 650,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(random_state)
    y_true_array = np.asarray(y_true)
    best_biases = np.zeros(y_proba.shape[1], dtype=float)
    best_score = competition_score(
        y_true_array,
        labels_from_proba(
            y_proba,
            high_acuity_threshold=high_acuity_threshold,
            pediatric_high_acuity_threshold=pediatric_high_acuity_threshold,
            age=age,
            class_biases=best_biases,
        ),
        metric=metric,
    )

    candidate_scales = [0.08, 0.16, 0.28, 0.42, 0.65]
    for scale in candidate_scales:
        for _ in range(max(1, n_iter // len(candidate_scales))):
            candidate = best_biases + rng.normal(0.0, scale, size=y_proba.shape[1])
            candidate = candidate - candidate.mean()
            score = competition_score(
                y_true_array,
                labels_from_proba(
                    y_proba,
                    high_acuity_threshold=high_acuity_threshold,
                    pediatric_high_acuity_threshold=pediatric_high_acuity_threshold,
                    age=age,
                    class_biases=candidate,
                ),
                metric=metric,
            )
            if score > best_score:
                best_score = score
                best_biases = candidate

    for class_index in range(y_proba.shape[1]):
        for delta in np.round(np.arange(-0.8, 0.81, 0.04), 2):
            candidate = best_biases.copy()
            candidate[class_index] += delta
            candidate = candidate - candidate.mean()
            score = competition_score(
                y_true_array,
                labels_from_proba(
                    y_proba,
                    high_acuity_threshold=high_acuity_threshold,
                    pediatric_high_acuity_threshold=pediatric_high_acuity_threshold,
                    age=age,
                    class_biases=candidate,
                ),
                metric=metric,
            )
            if score > best_score:
                best_score = score
                best_biases = candidate
    return best_biases, float(best_score)


def tune_blend_weights(
    y_true: pd.Series | np.ndarray,
    proba_parts: list[np.ndarray],
    metric: str = "macro_f1",
    high_acuity_threshold: float = HIGH_ACUITY_ALERT_THRESHOLD,
    random_state: int = 42,
    n_iter: int = 1200,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(random_state)
    y_true_array = np.asarray(y_true)
    n_models = len(proba_parts)
    best_weights = np.ones(n_models, dtype=float) / n_models

    def score_weights(weights: np.ndarray) -> float:
        weights = weights / weights.sum()
        blended = np.zeros_like(proba_parts[0], dtype=float)
        for weight, proba in zip(weights, proba_parts):
            blended += weight * proba
        return competition_score(
            y_true_array,
            labels_from_proba(blended, high_acuity_threshold=high_acuity_threshold),
            metric=metric,
        )

    best_score = score_weights(best_weights)
    candidates = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.50, 0.30, 0.20]),
        np.array([0.30, 0.50, 0.20]),
        np.array([0.25, 0.30, 0.45]),
    ]
    for candidate in candidates:
        if len(candidate) == n_models:
            score = score_weights(candidate)
            if score > best_score:
                best_score = score
                best_weights = candidate.astype(float)

    for alpha in [0.25, 0.6, 1.0, 2.0, 5.0]:
        for _ in range(max(1, n_iter // 5)):
            candidate = rng.dirichlet(np.full(n_models, alpha))
            score = score_weights(candidate)
            if score > best_score:
                best_score = score
                best_weights = candidate

    return best_weights / best_weights.sum(), float(best_score)


def _fit_meta_model(meta_model: str, x_meta: np.ndarray, y: pd.Series | np.ndarray):
    scaler = None
    if meta_model == "logreg":
        model = LogisticRegression(max_iter=1200, class_weight="balanced", multi_class="auto")
        model.fit(x_meta, np.asarray(y) - 1)
        return model, scaler
    if meta_model == "ridge":
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_meta)
        model = RidgeClassifier(class_weight="balanced")
        model.fit(x_scaled, np.asarray(y) - 1)
        return model, scaler
    raise ValueError(f"Unsupported stack meta model: {meta_model}")


def _fit_calibration_model(x_meta: np.ndarray, y: pd.Series | np.ndarray):
    model = LogisticRegression(max_iter=1200, C=0.7)
    model.fit(x_meta, np.asarray(y) - 1)
    return model


def fit_probability_calibrator(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    calibrator: str = "logreg",
) -> ProbabilityCalibrator:
    if calibrator == "isotonic":
        y_array = np.asarray(y_true).astype(int)
        calibrators = []
        for class_label in range(1, y_proba.shape[1] + 1):
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(y_proba[:, class_label - 1], (y_array == class_label).astype(float))
            calibrators.append(iso)
        return ProbabilityCalibrator(model=calibrators, scaler=None, method="isotonic")
    if calibrator != "logreg":
        raise ValueError(f"Unsupported calibrator: {calibrator}")
    model = _fit_calibration_model(y_proba, y_true)
    return ProbabilityCalibrator(model=model, scaler=None, method=calibrator)


def cross_fit_probability_calibration(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    calibrator: str = "logreg",
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, ProbabilityCalibrator]:
    """Calibrate OOF probabilities without evaluating the calibrator in-sample."""
    y = pd.Series(np.asarray(y_true, dtype=int)).reset_index(drop=True)
    proba = np.asarray(y_proba, dtype=float)
    if len(y) != len(proba):
        raise ValueError("y_true and y_proba must contain the same number of rows.")

    min_class_count = int(y.value_counts().min())
    calibration_splits = min(max(2, int(n_splits)), min_class_count)
    splitter = StratifiedKFold(
        n_splits=calibration_splits,
        shuffle=True,
        random_state=random_state,
    )
    calibrated_oof = np.zeros_like(proba, dtype=float)
    for train_idx, valid_idx in splitter.split(proba, y):
        fold_calibrator = fit_probability_calibrator(
            y.iloc[train_idx],
            proba[train_idx],
            calibrator=calibrator,
        )
        calibrated_oof[valid_idx] = fold_calibrator.transform(proba[valid_idx])

    final_calibrator = fit_probability_calibrator(y, proba, calibrator=calibrator)
    return calibrated_oof, final_calibrator


def _meta_oof_proba(
    x_meta: np.ndarray,
    y: pd.Series,
    n_splits: int,
    random_state: int,
    meta_model: str,
) -> np.ndarray:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_proba = np.zeros((len(y), 5), dtype=float)
    for train_idx, valid_idx in splitter.split(x_meta, y):
        model, scaler = _fit_meta_model(meta_model, x_meta[train_idx], y.iloc[train_idx])
        x_valid = scaler.transform(x_meta[valid_idx]) if scaler is not None else x_meta[valid_idx]
        if hasattr(model, "predict_proba"):
            oof_proba[valid_idx] = model.predict_proba(x_valid)
        else:
            scores = model.decision_function(x_valid)
            scores = scores - scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            oof_proba[valid_idx] = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    return oof_proba


def _cross_validated_proba(
    df: pd.DataFrame,
    model_name: str,
    target: str,
    n_splits: int,
    random_state: int,
    cv_strategy: str = "stratified",
    feature_set: str = "full",
    text_profile: str = "full",
) -> np.ndarray:
    y = df[target].astype(int)
    oof_proba = np.zeros((len(df), 5), dtype=float)
    for fold, (train_idx, valid_idx) in enumerate(_cv_splits(df, y, n_splits, random_state, cv_strategy), start=1):
        train_df = df.iloc[train_idx].copy()
        valid_df = df.iloc[valid_idx].copy()
        pipeline = build_pipeline_for_model(
            model_name,
            random_state + fold - 1,
            feature_set=feature_set,
            text_profile=text_profile,
        )
        fit_pipeline(pipeline, train_df, target=target)
        oof_proba[valid_idx] = predict_proba_acuity(pipeline, valid_df)
    return oof_proba


def cross_validate_oof(
    df: pd.DataFrame,
    model_name: str = "ensemble",
    target: str = TARGET_COLUMN,
    n_splits: int = 5,
    random_state: int = 42,
    metric: str = "macro_f1",
    high_acuity_threshold: float = HIGH_ACUITY_ALERT_THRESHOLD,
    tune_threshold: bool = False,
    tune_pediatric: bool = False,
    calibrate_proba: bool = False,
    calibrator: str = "logreg",
    stack_meta: str = "logreg",
    tune_biases: bool = False,
    bias_search_iterations: int = 650,
    cv_repeats: int = 1,
    blend_search_iterations: int = 1200,
    cv_strategy: str = "stratified",
    feature_set: str = "full",
    text_profile: str = "full",
    ordinal_smoothing: float = 0.0,
    tune_ordinal_smoothing_flag: bool = False,
    min_high_acuity_recall: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, float, float | None, ProbabilityCalibrator | None, np.ndarray | None, float]:
    y = df[target].astype(int)
    cv_repeats = max(1, int(cv_repeats))
    if model_name in {"stack", "weighted_blend"}:
        stack_oof_parts = [
            _cross_validated_proba(
                df,
                base_model,
                target,
                n_splits,
                random_state + index * 101,
                cv_strategy=cv_strategy,
                feature_set=feature_set,
                text_profile=text_profile,
            )
            for index, base_model in enumerate(STACK_BASE_MODELS)
        ]
        if model_name == "weighted_blend":
            blend_weights, _ = tune_blend_weights(
                y,
                stack_oof_parts,
                metric=metric,
                high_acuity_threshold=high_acuity_threshold,
                random_state=random_state + 707,
                n_iter=blend_search_iterations,
            )
            oof_proba = np.zeros_like(stack_oof_parts[0], dtype=float)
            for weight, proba in zip(blend_weights, stack_oof_parts):
                oof_proba += weight * proba
        else:
            x_meta = np.hstack(stack_oof_parts)
            oof_proba = _meta_oof_proba(x_meta, y, n_splits=n_splits, random_state=random_state + 999, meta_model=stack_meta)
        fold_rows = []
    else:
        oof_proba = np.zeros((len(df), 5), dtype=float)
        oof_counts = np.zeros(len(df), dtype=float)
        fold_rows = []

        for repeat in range(cv_repeats):
            split_seed = random_state + repeat * 1009
            for fold, (train_idx, valid_idx) in enumerate(_cv_splits(df, y, n_splits, split_seed, cv_strategy), start=1):
                train_df = df.iloc[train_idx].copy()
                valid_df = df.iloc[valid_idx].copy()
                pipeline = build_pipeline_for_model(
                    model_name,
                    random_state + repeat * 1009 + fold - 1,
                    feature_set=feature_set,
                    text_profile=text_profile,
                )
                fit_pipeline(pipeline, train_df, target=target)
                fold_proba = predict_proba_acuity(pipeline, valid_df)
                fold_pred = labels_from_proba(fold_proba, high_acuity_threshold)
                oof_proba[valid_idx] += fold_proba
                oof_counts[valid_idx] += 1
                fold_metrics = summarize_metrics(valid_df[target].astype(int), fold_pred)
                fold_rows.append(
                    {
                        "fold": f"r{repeat + 1}_f{fold}",
                        "metric": metric,
                        "high_acuity_threshold": high_acuity_threshold,
                        "competition_score": competition_score(valid_df[target].astype(int), fold_pred, metric=metric),
                        **fold_metrics,
                        **calibration_metrics(valid_df[target].astype(int), fold_proba),
                    }
                )
        oof_proba = oof_proba / np.maximum(oof_counts.reshape(-1, 1), 1)

    fitted_calibrator = None
    if calibrate_proba:
        oof_proba, fitted_calibrator = cross_fit_probability_calibration(
            y,
            oof_proba,
            calibrator=calibrator,
            n_splits=n_splits,
            random_state=random_state + 4049,
        )

    tuned_threshold = high_acuity_threshold
    if tune_threshold:
        tuned_threshold, _ = tune_high_acuity_threshold(
            y,
            oof_proba,
            metric=metric,
            min_high_acuity_recall=min_high_acuity_recall,
        )
    tuned_smoothing = float(ordinal_smoothing)
    if tune_ordinal_smoothing_flag:
        tuned_smoothing, _ = tune_ordinal_smoothing(
            y,
            oof_proba,
            metric=metric,
            high_acuity_threshold=tuned_threshold,
        )
    oof_proba = smooth_ordinal_proba(oof_proba, tuned_smoothing)
    pediatric_threshold = None
    if tune_pediatric and "age" in df.columns:
        pediatric_threshold, _ = tune_pediatric_threshold(
            y,
            oof_proba,
            df["age"],
            metric=metric,
            high_acuity_threshold=tuned_threshold,
            min_high_acuity_recall=min_high_acuity_recall,
        )
    class_biases = None
    if tune_biases:
        class_biases, _ = tune_class_biases(
            y,
            oof_proba,
            metric=metric,
            high_acuity_threshold=tuned_threshold,
            pediatric_high_acuity_threshold=pediatric_threshold,
            age=df["age"] if "age" in df.columns else None,
            random_state=random_state + 2027,
            n_iter=bias_search_iterations,
        )

    oof_pred = labels_from_proba(
        oof_proba,
        tuned_threshold,
        pediatric_high_acuity_threshold=pediatric_threshold,
        age=df["age"] if "age" in df.columns else None,
        class_biases=class_biases,
    )
    oof = df.copy()
    oof["oof_predicted_acuity"] = oof_pred
    oof["oof_model_confidence"] = oof_proba.max(axis=1)
    oof["oof_p_high_acuity"] = oof_proba[:, 0] + oof_proba[:, 1]
    for index in range(5):
        oof[f"oof_p_acuity_{index + 1}"] = oof_proba[:, index]

    fold_scores = pd.DataFrame(fold_rows)
    overall = {
        "fold": "OOF",
        "metric": metric,
        "high_acuity_threshold": tuned_threshold,
        "pediatric_high_acuity_threshold": pediatric_threshold,
        "calibrated_proba": calibrate_proba,
        "cv_repeats": cv_repeats,
        "cv_strategy": cv_strategy,
        "ordinal_smoothing": tuned_smoothing,
        "min_high_acuity_recall": min_high_acuity_recall,
        "class_biases": "" if class_biases is None else ",".join(f"{value:.6f}" for value in class_biases),
        "competition_score": competition_score(y, oof_pred, metric=metric),
        **summarize_metrics(y, oof_pred),
        **calibration_metrics(y, oof_proba),
    }
    fold_scores = pd.concat([fold_scores, pd.DataFrame([overall])], ignore_index=True)
    return fold_scores, oof, oof_proba, tuned_threshold, pediatric_threshold, fitted_calibrator, class_biases, tuned_smoothing


def fit_stacked_ensemble(
    train_df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    base_seed: int = 42,
    n_splits: int = 5,
    stack_meta: str = "logreg",
    cv_strategy: str = "stratified",
    feature_set: str = "full",
    text_profile: str = "full",
) -> StackedProbabilityEnsemble:
    y = train_df[target].astype(int)
    stack_oof_parts = [
        _cross_validated_proba(
            train_df,
            base_model,
            target,
            n_splits,
            base_seed + index * 101,
            cv_strategy=cv_strategy,
            feature_set=feature_set,
            text_profile=text_profile,
        )
        for index, base_model in enumerate(STACK_BASE_MODELS)
    ]
    x_meta = np.hstack(stack_oof_parts)
    meta_model, scaler = _fit_meta_model(stack_meta, x_meta, y)
    base_pipelines = [
        fit_pipeline(
            build_pipeline_for_model(base_model, base_seed + index, feature_set=feature_set, text_profile=text_profile),
            train_df,
            target=target,
        )
        for index, base_model in enumerate(STACK_BASE_MODELS)
    ]
    return StackedProbabilityEnsemble(
        base_models=STACK_BASE_MODELS.copy(),
        base_pipelines=base_pipelines,
        meta_model=meta_model,
        scaler=scaler,
    )


def fit_weighted_blend_ensemble(
    train_df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    base_seed: int = 42,
    n_splits: int = 5,
    metric: str = "macro_f1",
    blend_search_iterations: int = 1200,
    cv_strategy: str = "stratified",
    feature_set: str = "full",
    text_profile: str = "full",
) -> WeightedProbabilityEnsemble:
    y = train_df[target].astype(int)
    oof_parts = [
        _cross_validated_proba(
            train_df,
            base_model,
            target,
            n_splits,
            base_seed + index * 101,
            cv_strategy=cv_strategy,
            feature_set=feature_set,
            text_profile=text_profile,
        )
        for index, base_model in enumerate(STACK_BASE_MODELS)
    ]
    weights, _ = tune_blend_weights(
        y,
        oof_parts,
        metric=metric,
        random_state=base_seed + 707,
        n_iter=blend_search_iterations,
    )
    base_pipelines = [
        fit_pipeline(
            build_pipeline_for_model(base_model, base_seed + index, feature_set=feature_set, text_profile=text_profile),
            train_df,
            target=target,
        )
        for index, base_model in enumerate(STACK_BASE_MODELS)
    ]
    return WeightedProbabilityEnsemble(
        base_models=STACK_BASE_MODELS.copy(),
        base_pipelines=base_pipelines,
        weights=weights,
    )


def fit_seed_ensemble(
    train_df: pd.DataFrame,
    model_name: str = "ensemble",
    target: str = TARGET_COLUMN,
    base_seed: int = 42,
    n_seeds: int = 1,
    n_splits: int = 5,
    stack_meta: str = "logreg",
    metric: str = "macro_f1",
    blend_search_iterations: int = 1200,
    cv_strategy: str = "stratified",
    feature_set: str = "full",
    text_profile: str = "full",
) -> list[object]:
    pipelines = []
    for offset in range(n_seeds):
        if model_name == "stack":
            pipelines.append(
                fit_stacked_ensemble(
                    train_df,
                    target=target,
                    base_seed=base_seed + offset,
                    n_splits=n_splits,
                    stack_meta=stack_meta,
                    cv_strategy=cv_strategy,
                    feature_set=feature_set,
                    text_profile=text_profile,
                )
            )
        elif model_name == "weighted_blend":
            pipelines.append(
                fit_weighted_blend_ensemble(
                    train_df,
                    target=target,
                    base_seed=base_seed + offset,
                    n_splits=n_splits,
                    metric=metric,
                    blend_search_iterations=blend_search_iterations,
                    cv_strategy=cv_strategy,
                    feature_set=feature_set,
                    text_profile=text_profile,
                )
            )
        else:
            pipeline = build_pipeline_for_model(
                model_name,
                base_seed + offset,
                feature_set=feature_set,
                text_profile=text_profile,
            )
            pipelines.append(fit_pipeline(pipeline, train_df, target=target))
    return pipelines


def average_seed_proba(pipelines: list[object], df: pd.DataFrame) -> np.ndarray:
    if not pipelines:
        raise ValueError("At least one fitted pipeline is required for inference.")
    probabilities = []
    for pipeline in pipelines:
        if isinstance(pipeline, CalibratedProbabilityEnsemble):
            probabilities.append(pipeline.predict_proba(df))
        elif isinstance(pipeline, StackedProbabilityEnsemble):
            probabilities.append(pipeline.predict_proba(df))
        elif isinstance(pipeline, WeightedProbabilityEnsemble):
            probabilities.append(pipeline.predict_proba(df))
        else:
            probabilities.append(predict_proba_acuity(pipeline, df))
    return np.mean(probabilities, axis=0)


def predict_seed_ensemble(
    pipelines: list[object],
    df: pd.DataFrame,
    high_acuity_threshold: float = HIGH_ACUITY_ALERT_THRESHOLD,
    pediatric_high_acuity_threshold: float | None = None,
    class_biases: np.ndarray | list[float] | None = None,
    ordinal_smoothing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    y_proba = average_seed_proba(pipelines, df)
    y_proba = smooth_ordinal_proba(y_proba, ordinal_smoothing)
    return (
        labels_from_proba(
            y_proba,
            high_acuity_threshold=high_acuity_threshold,
            pediatric_high_acuity_threshold=pediatric_high_acuity_threshold,
            age=df["age"] if "age" in df.columns else None,
            class_biases=class_biases,
        ),
        y_proba,
    )


def make_submission(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    id_column: str | None = None,
    target: str = TARGET_COLUMN,
    include_proba: bool = False,
) -> pd.DataFrame:
    if id_column and id_column in test_df.columns:
        submission = pd.DataFrame({id_column: test_df[id_column].values})
    else:
        submission = pd.DataFrame({"id": np.arange(len(test_df))})
    submission[target] = y_pred.astype(int)
    if include_proba and y_proba is not None:
        for index in range(5):
            submission[f"p_acuity_{index + 1}"] = y_proba[:, index]
    return submission


def save_submission(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    path: str | Path,
    id_column: str | None = None,
    target: str = TARGET_COLUMN,
    include_proba: bool = False,
) -> pd.DataFrame:
    submission = make_submission(test_df, y_pred, y_proba, id_column=id_column, target=target, include_proba=include_proba)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return submission
