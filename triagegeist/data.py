from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .config import (
    CANONICAL_COLUMNS,
    HISTORY_COLUMNS,
    JOIN_KEY_CANDIDATES,
    LEAKAGE_COLUMN_PATTERNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    TEXT_COLUMN,
)
from .synthetic import generate_demo_triage_data


COMMON_COLUMN_ALIASES = {
    "encounter": "encounter_id",
    "encounterid": "encounter_id",
    "visit": "visit_id",
    "visitid": "visit_id",
    "stay": "stay_id",
    "stayid": "stay_id",
    "patient": "patient_id",
    "patientid": "patient_id",
    "triage_acuity": TARGET_COLUMN,
    "esi": TARGET_COLUMN,
    "esi_score": TARGET_COLUMN,
    "acuity_level": TARGET_COLUMN,
    "triage_score": TARGET_COLUMN,
    "immedr": TARGET_COLUMN,
    "temperature": "temperature_c",
    "temp": "temperature_c",
    "tempf": "temperature_f",
    "sbp": "systolic_bp",
    "sysbp": "systolic_bp",
    "bpsys": "systolic_bp",
    "bpdias": "diastolic_bp",
    "spo2": "oxygen_saturation",
    "o2sat": "oxygen_saturation",
    "popct": "oxygen_saturation",
    "rr": "respiratory_rate",
    "respr": "respiratory_rate",
    "hr": "heart_rate",
    "pulse": "heart_rate",
    "pain": "pain_score",
    "painscale": "pain_score",
    "num_prior_ed_visits_12m": "num_prior_visits",
    "prior_ed_visits_12m": "num_prior_visits",
    "prior_visits_12m": "num_prior_visits",
    "arrival_time": "arrival_datetime",
    "arrival_datetime_utc": "arrival_datetime",
    "checkin_time": "arrival_datetime",
    "check_in_time": "arrival_datetime",
    "registration_time": "arrival_datetime",
    "triage_time": "arrival_datetime",
    "queue_length": "waiting_count",
    "waiting_room_count": "waiting_count",
    "patients_waiting": "waiting_count",
    "arrivals_last_hour": "hourly_arrivals",
    "hourly_arrival_count": "hourly_arrivals",
    "ed_census": "ed_occupancy",
    "current_ed_occupancy": "ed_occupancy",
    "symptom_text": "chief_complaint",
    "symptoms": "chief_complaint",
    "complaint": "chief_complaint",
    "chief_complaints": "chief_complaint",
    "chief_complaint_raw": "chief_complaint",
    "chiefcomplaint": "chief_complaint",
    "rfv1": "chief_complaint",
    "arrivalmode": "arrival_mode",
    "arrive_mode": "arrival_mode",
    "arrems": "arrival_mode",
    "shift": "arrival_shift",
    "arrival_season": "season",
    "transport_origin": "arrival_source",
    "residnce": "arrival_source",
    "race": "race_ethnicity",
    "ethnicity": "race_ethnicity",
    "racereth": "race_ethnicity",
    "racer": "race_ethnicity",
    "paytyper": "insurance_type",
    "payer": "insurance_type",
    "insurance": "insurance_type",
    "htn": "hypertension",
    "hx_hypertension": "hypertension",
    "dm": "diabetes",
    "hx_diabetes": "diabetes",
    "hx_diabetes_type1": "diabetes",
    "hx_diabetes_type2": "diabetes",
    "diabetes_mellitus": "diabetes",
    "chf": "heart_failure",
    "hx_heart_failure": "heart_failure",
    "congestive_heart_failure": "heart_failure",
    "cad": "coronary_artery_disease",
    "hx_coronary_artery_disease": "coronary_artery_disease",
    "ckd": "chronic_kidney_disease",
    "hx_chronic_kidney_disease": "chronic_kidney_disease",
    "hx_ckd": "chronic_kidney_disease",
    "renal_disease": "chronic_kidney_disease",
    "prior_stroke": "stroke_history",
    "hx_stroke": "stroke_history",
    "hx_stroke_history": "stroke_history",
    "hx_stroke_prior": "stroke_history",
    "history_of_stroke": "stroke_history",
    "hx_asthma": "asthma",
    "hx_copd": "copd",
    "malignancy": "cancer",
    "hx_malignancy": "cancer",
    "hx_cancer": "cancer",
    "hx_immunosuppressed": "immunosuppressed",
    "immunocompromised": "immunosuppressed",
    "hx_pregnant": "pregnant",
    "pregnancy": "pregnant",
}


NHAMCS_TRIAGE_MAP = {
    "immediate": 1,
    "emergent": 2,
    "urgent": 3,
    "semi-urgent": 4,
    "semi urgent": 4,
    "less urgent": 4,
    "nonurgent": 5,
    "non-urgent": 5,
}


def detect_leakage_columns(columns: list[str] | pd.Index) -> list[str]:
    allowed_prior_history = {"num_prior_admissions_12m", "prior_admissions_12m"}
    detected = []
    for column in columns:
        normalized = str(column).strip().lower().replace(" ", "_").replace("-", "_")
        if normalized in allowed_prior_history:
            continue
        if any(pattern in normalized for pattern in LEAKAGE_COLUMN_PATTERNS):
            detected.append(str(column))
    return sorted(set(detected))


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for column in df.columns:
        key = column.strip().lower().replace(" ", "_").replace("-", "_")
        key = COMMON_COLUMN_ALIASES.get(key, key)
        renamed[column] = key
    normalized = df.rename(columns=renamed)
    if not normalized.columns.has_duplicates:
        return normalized

    output = pd.DataFrame(index=normalized.index)
    for column in dict.fromkeys(normalized.columns):
        duplicate_block = normalized.loc[:, normalized.columns == column]
        if duplicate_block.shape[1] == 1:
            output[column] = duplicate_block.iloc[:, 0]
        else:
            output[column] = duplicate_block.bfill(axis=1).iloc[:, 0]
    return output


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    if "age_group" in df.columns or "age" not in df.columns:
        return df
    bins = [-1, 17, 39, 64, 79, 150]
    labels = ["0-17", "18-39", "40-64", "65-79", "80+"]
    df = df.copy()
    df["age_group"] = pd.cut(df["age"], bins=bins, labels=labels).astype("object")
    return df


def _read_normalized_table(path: str | Path) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if data_path.suffix.lower() == ".sav":
        return normalize_column_names(pd.read_spss(data_path))
    return normalize_column_names(pd.read_csv(data_path))


def _clean_missing_markers(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    missing = {
        "",
        "blank",
        "not applicable",
        "unknown",
        "not ascertained",
        "no entry made",
        "not applicable, no medication listed",
    }
    normalized = series.astype(str).str.strip()
    return series.mask(normalized.str.lower().isin(missing))


def _coerce_target(df: pd.DataFrame, target: str = TARGET_COLUMN) -> pd.DataFrame:
    if target not in df.columns:
        return df
    df = df.copy()
    if pd.api.types.is_numeric_dtype(df[target]):
        df[target] = pd.to_numeric(df[target], errors="coerce")
    else:
        normalized = df[target].astype(str).str.strip().str.lower()
        df[target] = normalized.map(NHAMCS_TRIAGE_MAP)
    df = df[df[target].isin([1, 2, 3, 4, 5])].copy()
    df[target] = df[target].astype(int)
    return df


def _finalize_clinical_columns(df: pd.DataFrame, target: str = TARGET_COLUMN) -> pd.DataFrame:
    df = df.copy()
    for column in df.columns:
        df[column] = _clean_missing_markers(df[column])

    if "temperature_c" not in df.columns and "temperature_f" in df.columns:
        temp_f = pd.to_numeric(df["temperature_f"], errors="coerce")
        df["temperature_c"] = (temp_f - 32) * 5 / 9
    elif "temperature_c" in df.columns and "temperature_f" in df.columns:
        temp_c = pd.to_numeric(df["temperature_c"], errors="coerce")
        temp_f = pd.to_numeric(df["temperature_f"], errors="coerce")
        df["temperature_c"] = temp_c.fillna((temp_f - 32) * 5 / 9)

    numeric_like = NUMERIC_COLUMNS + ["temperature_f"]
    for column in NUMERIC_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    for column in numeric_like:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "pain_score" in df.columns:
        df["pain_score"] = pd.to_numeric(
            pd.to_numeric(df["pain_score"], errors="coerce").replace(-1, pd.NA),
            errors="coerce",
        )
    if "gcs_total" in df.columns:
        df["gcs_total"] = pd.to_numeric(df["gcs_total"], errors="coerce").clip(3, 15)
    if "arrival_hour" in df.columns:
        df["arrival_hour"] = pd.to_numeric(df["arrival_hour"], errors="coerce")

    categorical_defaults = [
        "arrival_mode",
        "arrival_source",
        "race_ethnicity",
        "insurance_type",
        "arrival_day",
        "sex",
        "site_id",
        "triage_nurse_id",
        "language",
        "pain_location",
        "mental_status_triage",
        "chief_complaint_system",
        "arrival_shift",
        "season",
    ]
    for column in categorical_defaults:
        if column not in df.columns:
            df[column] = "unknown"
        df[column] = df[column].astype("object").fillna("unknown")
    if TEXT_COLUMN in df.columns:
        df[TEXT_COLUMN] = df[TEXT_COLUMN].astype("object").fillna("").astype(str)
    else:
        df[TEXT_COLUMN] = ""

    return _coerce_target(df, target=target)


def _read_normalized_csv(path: str | Path) -> pd.DataFrame:
    return _finalize_clinical_columns(_read_normalized_table(path))


def _coerce_history_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    truthy = {"1", "true", "t", "yes", "y", "present", "positive"}
    falsy = {"0", "false", "f", "no", "n", "absent", "negative"}
    for column in HISTORY_COLUMNS:
        if column not in df.columns:
            df[column] = 0
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).clip(0, 1)
        else:
            normalized = df[column].astype(str).str.strip().str.lower()
            df[column] = normalized.map(lambda value: 1 if value in truthy else 0 if value in falsy else pd.NA)
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).clip(0, 1)
    return df


def _join_keys(left: pd.DataFrame, right: pd.DataFrame) -> list[str]:
    return [column for column in JOIN_KEY_CANDIDATES if column in left.columns and column in right.columns]


def _merge_optional_frame(base: pd.DataFrame, extra: pd.DataFrame | None, preferred_columns: list[str]) -> pd.DataFrame:
    if extra is None:
        return base

    extra = extra.copy()
    keys = _join_keys(base, extra)
    if keys:
        keep_columns = keys + [column for column in preferred_columns if column in extra.columns and column not in keys]
        output = base.merge(extra[keep_columns].drop_duplicates(subset=keys), on=keys, how="left", suffixes=("", "_extra"))
        for column in preferred_columns:
            extra_column = f"{column}_extra"
            if extra_column in output.columns:
                output[column] = output[extra_column].combine_first(output.get(column))
                output = output.drop(columns=[extra_column])
        return output

    if len(extra) != len(base):
        raise ValueError(
            "Could not find a shared join key between datasets, and row counts differ. "
            "Add one of these columns to each file: " + ", ".join(JOIN_KEY_CANDIDATES)
        )

    output = base.reset_index(drop=True).copy()
    extra = extra.reset_index(drop=True)
    for column in preferred_columns:
        if column in extra.columns:
            output[column] = extra[column]
    return output


def load_multi_source_triage_dataset(
    train_path: str | Path,
    complaints_path: str | Path | None = None,
    history_path: str | Path | None = None,
) -> pd.DataFrame:
    train_df = _read_normalized_csv(train_path)
    complaints_df = _read_normalized_csv(complaints_path) if complaints_path else None
    history_df = _read_normalized_csv(history_path) if history_path else None

    df = _merge_optional_frame(train_df, complaints_df, [TEXT_COLUMN])
    df = _merge_optional_frame(df, history_df, HISTORY_COLUMNS)
    df = _coerce_history_columns(df)
    df = add_age_group(df)
    return df


def load_triage_dataset(
    input_path: str | Path | None = None,
    complaints_path: str | Path | None = None,
    history_path: str | Path | None = None,
    use_demo: bool = False,
    n_rows: int = 8000,
    random_state: int = 42,
) -> pd.DataFrame:
    if use_demo or input_path is None:
        return _coerce_history_columns(generate_demo_triage_data(n_rows=n_rows, random_state=random_state))

    if complaints_path or history_path:
        return load_multi_source_triage_dataset(input_path, complaints_path, history_path)

    df = _read_normalized_csv(input_path)
    df = _coerce_history_columns(df)
    df = add_age_group(df)
    return df


def validate_required_columns(df: pd.DataFrame, target: str = TARGET_COLUMN) -> None:
    required = set(CANONICAL_COLUMNS)
    required.remove(TARGET_COLUMN)
    required.add(target)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
            + ". Add an adapter in triagegeist/data.py or rename your dataset columns."
        )

    bad_numeric = [column for column in NUMERIC_COLUMNS if column in df.columns and not pd.api.types.is_numeric_dtype(df[column])]
    if bad_numeric:
        raise ValueError(f"These columns should be numeric: {', '.join(bad_numeric)}")


def validate_feature_columns(df: pd.DataFrame) -> None:
    required = set(CANONICAL_COLUMNS)
    required.remove(TARGET_COLUMN)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            "Missing required feature columns: "
            + ", ".join(missing)
            + ". Test/inference files should contain the same intake fields as training data, without the target."
        )

    bad_numeric = [column for column in NUMERIC_COLUMNS if column in df.columns and not pd.api.types.is_numeric_dtype(df[column])]
    if bad_numeric:
        raise ValueError(f"These columns should be numeric: {', '.join(bad_numeric)}")


def audit_feature_leakage(df: pd.DataFrame, feature_columns: list[str], strict: bool = True) -> pd.DataFrame:
    detected = detect_leakage_columns(df.columns)
    feature_leaks = sorted(set(detected).intersection(feature_columns))
    audit = pd.DataFrame(
        {
            "column": detected,
            "status": ["blocked_from_features" if column not in feature_leaks else "feature_leak" for column in detected],
        }
    )
    if strict and feature_leaks:
        raise ValueError(
            "Potential leakage columns are present in model features: "
            + ", ".join(feature_leaks)
            + ". Remove downstream outcome/intervention fields before training."
        )
    return audit


def high_purity_feature_audit(
    df: pd.DataFrame,
    feature_columns: list[str],
    target: str = TARGET_COLUMN,
    min_group_size: int = 20,
    suspicious_purity: float = 0.98,
    min_coverage: float = 0.20,
) -> pd.DataFrame:
    if target not in df.columns:
        return pd.DataFrame(
            columns=[
                "feature",
                "n_groups",
                "covered_rows",
                "coverage",
                "mean_purity",
                "p95_purity",
                "max_purity",
                "perfect_groups",
                "suspicious",
            ]
        )
    rows = []
    y = df[target].astype(int)
    for column in feature_columns:
        if column not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            values = pd.qcut(
                pd.to_numeric(df[column], errors="coerce").rank(method="first"),
                q=min(20, max(2, df[column].nunique(dropna=True))),
                duplicates="drop",
            ).astype("object")
        else:
            values = df[column].fillna("__MISSING__").astype(str)
        grouped = pd.DataFrame({"value": values, "target": y}).groupby("value")["target"].agg(
            n="count",
            purity=lambda series: series.value_counts(normalize=True).max(),
        )
        eligible = grouped[grouped["n"] >= min_group_size]
        if eligible.empty:
            continue
        covered_rows = int(eligible["n"].sum())
        coverage = covered_rows / max(len(df), 1)
        mean_purity = float(eligible["purity"].mean())
        p95_purity = float(eligible["purity"].quantile(0.95))
        max_purity = float(eligible["purity"].max())
        perfect_groups = int((eligible["purity"] >= 1.0).sum())
        rows.append(
            {
                "feature": column,
                "n_groups": int(len(eligible)),
                "covered_rows": covered_rows,
                "coverage": coverage,
                "mean_purity": mean_purity,
                "p95_purity": p95_purity,
                "max_purity": max_purity,
                "perfect_groups": perfect_groups,
                "suspicious": bool(coverage >= min_coverage and p95_purity >= suspicious_purity),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["suspicious", "p95_purity", "coverage"], ascending=[False, False, False])


def adversarial_validation_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: list[str],
    text_column: str = TEXT_COLUMN,
    random_state: int = 42,
) -> pd.DataFrame:
    common_features = [column for column in feature_columns if column in train_df.columns and column in test_df.columns]
    if not common_features:
        return pd.DataFrame(columns=["auc", "interpretation"])
    train_sample = train_df[common_features].copy()
    test_sample = test_df[common_features].copy()
    train_sample["_is_test"] = 0
    test_sample["_is_test"] = 1
    combined = pd.concat([train_sample, test_sample], ignore_index=True)
    y = combined.pop("_is_test").astype(int)

    numeric_columns = [column for column in common_features if pd.api.types.is_numeric_dtype(combined[column])]
    categorical_columns = [
        column
        for column in common_features
        if column != text_column and not pd.api.types.is_numeric_dtype(combined[column])
    ]
    transformers = []
    if numeric_columns:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]), numeric_columns))
    if categorical_columns:
        transformers.append(
            (
                "cat",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]),
                categorical_columns,
            )
        )
    if text_column in common_features:
        transformers.append(
            (
                "text",
                TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=5000, sublinear_tf=True),
                text_column,
            )
        )
    if not transformers:
        return pd.DataFrame(columns=["auc", "interpretation"])
    model = Pipeline(
        [
            ("features", ColumnTransformer(transformers=transformers, remainder="drop")),
            ("model", LogisticRegression(max_iter=600, class_weight="balanced", random_state=random_state)),
        ]
    )
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    oof = pd.Series(index=combined.index, dtype=float)
    for train_idx, valid_idx in splitter.split(combined, y):
        model.fit(combined.iloc[train_idx], y.iloc[train_idx])
        oof.iloc[valid_idx] = model.predict_proba(combined.iloc[valid_idx])[:, 1]
    auc = float(roc_auc_score(y, oof))
    if auc < 0.60:
        interpretation = "low train/test shift"
    elif auc < 0.75:
        interpretation = "moderate train/test shift"
    else:
        interpretation = "high train/test shift"
    return pd.DataFrame([{"auc": auc, "interpretation": interpretation}])
