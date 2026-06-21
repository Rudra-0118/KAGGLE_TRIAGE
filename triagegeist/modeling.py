from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .config import (
    BASE_CATEGORICAL_COLUMNS,
    HISTORY_COLUMNS,
    NUMERIC_COLUMNS,
    OPERATIONAL_NUMERIC_COLUMNS,
    HIGH_ACUITY_ALERT_THRESHOLD,
    TARGET_COLUMN,
    TEMPORAL_COLUMNS,
    TEXT_COLUMN,
)
from .features import ClinicalFeatureEngineer, build_preprocessor


FEATURE_COLUMNS = (
    NUMERIC_COLUMNS
    + HISTORY_COLUMNS
    + OPERATIONAL_NUMERIC_COLUMNS
    + TEMPORAL_COLUMNS
    + [column for column in BASE_CATEGORICAL_COLUMNS if column not in {"arrival_shift", "season"}]
    + [TEXT_COLUMN]
)


def prepare_xy(df: pd.DataFrame, target: str = TARGET_COLUMN) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    for column in FEATURE_COLUMNS:
        if column not in df.columns:
            if column in HISTORY_COLUMNS + OPERATIONAL_NUMERIC_COLUMNS:
                df[column] = 0
            elif column in NUMERIC_COLUMNS:
                df[column] = np.nan
            else:
                df[column] = ""
    x = df[FEATURE_COLUMNS].copy()
    x[TEXT_COLUMN] = x[TEXT_COLUMN].fillna("").astype(str)
    for column in HISTORY_COLUMNS:
        x[column] = pd.to_numeric(x[column], errors="coerce").fillna(0).clip(0, 1)
    for column in OPERATIONAL_NUMERIC_COLUMNS:
        x[column] = pd.to_numeric(x[column], errors="coerce").fillna(0)
    if target in df.columns:
        y = df[target].astype(int)
    else:
        y = pd.Series(index=df.index, dtype="int64", name=target)
    return x, y


def build_baseline_pipeline(random_state: int = 42, feature_set: str = "full", text_profile: str = "full") -> Pipeline:
    return Pipeline(
        steps=[
            ("clinical_features", ClinicalFeatureEngineer(random_state=random_state)),
            ("preprocess", build_preprocessor(feature_set=feature_set, text_profile=text_profile)),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    multi_class="auto",
                    n_jobs=None,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_xgb_pipeline(random_state: int = 42, feature_set: str = "full", text_profile: str = "full") -> Pipeline:
    return Pipeline(
        steps=[
            ("clinical_features", ClinicalFeatureEngineer(random_state=random_state)),
            ("preprocess", build_preprocessor(feature_set=feature_set, text_profile=text_profile)),
            ("model", _build_xgb_model(random_state)),
        ]
    )


def build_lgbm_pipeline(random_state: int = 42, feature_set: str = "full", text_profile: str = "full") -> Pipeline:
    return Pipeline(
        steps=[
            ("clinical_features", ClinicalFeatureEngineer(random_state=random_state)),
            ("preprocess", build_preprocessor(feature_set=feature_set, text_profile=text_profile)),
            ("model", _build_lgbm_model(random_state)),
        ]
    )


def build_catboost_pipeline(random_state: int = 42, feature_set: str = "full", text_profile: str = "full") -> Pipeline:
    return Pipeline(
        steps=[
            ("clinical_features", ClinicalFeatureEngineer(random_state=random_state)),
            ("preprocess", build_preprocessor(feature_set=feature_set, text_profile=text_profile)),
            ("model", _build_catboost_model(random_state)),
        ]
    )


def _build_catboost_model(random_state: int = 42):
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise ImportError(
            "CatBoost is not installed. Install project dependencies with: "
            "pip install -r requirements.txt"
        ) from exc

    return CatBoostClassifier(
        loss_function="MultiClass",
        iterations=650,
        learning_rate=0.045,
        depth=6,
        l2_leaf_reg=5.0,
        random_seed=random_state,
        verbose=False,
        allow_writing_files=False,
    )


def _build_lgbm_model(random_state: int = 42):
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise ImportError(
            "LightGBM is not installed. Install project dependencies with: "
            "pip install -r requirements.txt"
        ) from exc

    return LGBMClassifier(
        objective="multiclass",
        num_class=5,
        n_estimators=900,
        learning_rate=0.035,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=24,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=2.5,
        reg_alpha=0.05,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )


def _build_xgb_model(random_state: int = 42) -> XGBClassifier:
    return XGBClassifier(
        objective="multi:softprob",
        num_class=5,
        n_estimators=700,
        max_depth=3,
        learning_rate=0.035,
        min_child_weight=3.0,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=3.0,
        reg_alpha=0.05,
        gamma=0.02,
        eval_metric="mlogloss",
        random_state=random_state,
        tree_method="hist",
    )


def build_ensemble_pipeline(random_state: int = 42, feature_set: str = "full", text_profile: str = "full") -> Pipeline:
    ensemble = VotingClassifier(
        estimators=[
            ("catboost", _build_catboost_model(random_state)),
            ("lgbm", _build_lgbm_model(random_state)),
            ("xgb", _build_xgb_model(random_state)),
        ],
        voting="soft",
        weights=[1.15, 1.05, 1.0],
        n_jobs=None,
        flatten_transform=True,
    )
    return Pipeline(
        steps=[
            ("clinical_features", ClinicalFeatureEngineer(random_state=random_state)),
            ("preprocess", build_preprocessor(feature_set=feature_set, text_profile=text_profile)),
            ("model", ensemble),
        ]
    )


def _uses_zero_indexed_labels(pipeline: Pipeline) -> bool:
    model_name = pipeline.named_steps["model"].__class__.__name__
    return model_name in {"XGBClassifier", "LGBMClassifier", "VotingClassifier", "CatBoostClassifier"}


def split_train_test(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    test_size: float = 0.22,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(
        df,
        test_size=test_size,
        stratify=df[target],
        random_state=random_state,
    )


def fit_pipeline(
    pipeline: Pipeline,
    train_df: pd.DataFrame,
    target: str = TARGET_COLUMN,
) -> Pipeline:
    x_train, y_train = prepare_xy(train_df, target=target)

    if _uses_zero_indexed_labels(pipeline):
        y_encoded = y_train - 1
        base_weight = compute_sample_weight(class_weight="balanced", y=y_encoded)
        ordinal_harm_weight = np.where(y_encoded <= 1, 1.35, np.where(y_encoded == 2, 1.05, 0.92))
        sample_weight = base_weight * ordinal_harm_weight
        pipeline.fit(x_train, y_encoded, model__sample_weight=sample_weight)
    else:
        base_weight = compute_sample_weight(class_weight="balanced", y=y_train)
        ordinal_harm_weight = np.where(y_train <= 2, 1.35, np.where(y_train == 3, 1.05, 0.92))
        pipeline.fit(x_train, y_train, model__sample_weight=base_weight * ordinal_harm_weight)

    return pipeline


def predict_acuity(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    x, _ = prepare_xy(df)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*", category=UserWarning)
        raw_pred = pipeline.predict(x)
    if _uses_zero_indexed_labels(pipeline):
        predicted = raw_pred.astype(int) + 1
        proba = pipeline.predict_proba(x)
        p_high = proba[:, 0] + proba[:, 1]
        predicted[(predicted > 2) & (p_high >= HIGH_ACUITY_ALERT_THRESHOLD)] = 2
        return predicted
    return raw_pred.astype(int)


def predict_proba_acuity(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    x, _ = prepare_xy(df)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*", category=UserWarning)
        return pipeline.predict_proba(x)
