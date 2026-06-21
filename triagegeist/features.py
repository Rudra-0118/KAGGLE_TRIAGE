from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from .config import (
    CATEGORICAL_COLUMNS,
    DERIVED_NUMERIC_COLUMNS,
    HISTORY_COLUMNS,
    NUMERIC_COLUMNS,
    OPERATIONAL_NUMERIC_COLUMNS,
    PRUNED_CATEGORICAL_COLUMNS,
    PRUNED_DERIVED_NUMERIC_COLUMNS,
    SEMANTIC_TEXT_MODEL,
    STABLE_CATEGORICAL_COLUMNS,
    STABLE_DERIVED_NUMERIC_COLUMNS,
    TEMPORAL_COLUMNS,
    TEXT_COLUMN,
)

import warnings

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


ALL_NUMERIC_COLUMNS = NUMERIC_COLUMNS + HISTORY_COLUMNS + OPERATIONAL_NUMERIC_COLUMNS + DERIVED_NUMERIC_COLUMNS
PRUNED_NUMERIC_COLUMNS = NUMERIC_COLUMNS + HISTORY_COLUMNS + PRUNED_DERIVED_NUMERIC_COLUMNS
STABLE_NUMERIC_COLUMNS = NUMERIC_COLUMNS + HISTORY_COLUMNS + STABLE_DERIVED_NUMERIC_COLUMNS


COMPLAINT_SYNONYMS = [
    (r"\bshortness of breath\b|\bdifficulty breathing\b|\btrouble breathing\b|\bsob\b", "dyspnea"),
    (r"\bheart attack\b|\bmyocardial infarction\b|\bstemi\b|\bnstemi\b", "acute coronary syndrome"),
    (r"\bfainted\b|\bpassed out\b|\bloss of consciousness\b|\bloc\b", "syncope"),
    (r"\baltered mental status\b|\bams\b|\bconfused\b|\bconfusion\b", "altered mental status"),
    (r"\bhigh fever\b|\bfebrile\b|\btemperature\b", "fever"),
    (r"\btummy pain\b|\bstomach pain\b|\babdo pain\b|\babdominal pain\b", "abdominal pain"),
    (r"\bthrowing up\b|\bvomiting\b|\bemesis\b", "vomiting"),
    (r"\bpee\b|\burinary\b|\bdysuria\b", "urinary symptom"),
    (r"\bweak\b|\bweakness\b|\bfatigue\b|\bmalaise\b", "weakness"),
]


def normalize_complaint_text(text: pd.Series) -> pd.Series:
    normalized = text.fillna("").astype(str).str.lower()
    normalized = normalized.str.replace(r"[_/\\-]+", " ", regex=True)
    normalized = normalized.str.replace(r"\b\d+(\.\d+)?\b", " number ", regex=True)
    normalized = normalized.str.replace(r"\b(left|right|bilateral|upper|lower|mild|moderate|severe|worsening|intermittent|acute|chronic)\b", " ", regex=True)
    for pattern, replacement in COMPLAINT_SYNONYMS:
        normalized = normalized.str.replace(pattern, replacement, regex=True)
    normalized = normalized.str.replace(r"[^a-z0-9\s]", " ", regex=True)
    normalized = normalized.str.replace(r"\s+", " ", regex=True).str.strip()
    return normalized

CLINICAL_ONTOLOGY = {
    "resuscitation": {
        "patterns": [
            r"\bstemi\b",
            r"cardiogenic shock",
            r"unresponsive",
            r"cardiac arrest",
            r"respiratory arrest",
            r"severe respiratory distress",
            r"major trauma",
            r"hypotensive",
        ],
        "weight": 1.25,
    },
    "cardiac": {
        "patterns": [
            r"chest pain",
            r"radiating to arm",
            r"diaphoresis",
            r"\bstemi\b",
            r"\bnstemi\b",
            r"myocardial infarction",
            r"palpitations",
            r"syncope",
        ],
        "weight": 0.55,
    },
    "respiratory": {
        "patterns": [
            r"shortness of breath",
            r"dyspnea",
            r"respiratory distress",
            r"wheezing",
            r"asthma",
            r"copd",
            r"hypoxia",
            r"cough",
        ],
        "weight": 0.55,
    },
    "neurologic": {
        "patterns": [
            r"stroke",
            r"facial droop",
            r"weakness",
            r"altered mental status",
            r"\bams\b",
            r"loss of consciousness",
            r"confusion",
            r"seizure",
            r"syncope",
            r"unresponsive",
        ],
        "weight": 0.65,
    },
    "sepsis_infection": {
        "patterns": [
            r"sepsis",
            r"fever",
            r"infection",
            r"wound infection",
            r"pneumonia",
            r"cellulitis",
            r"rigors",
        ],
        "weight": 0.50,
    },
    "trauma": {
        "patterns": [
            r"major trauma",
            r"head injury",
            r"fall",
            r"motor vehicle",
            r"laceration",
            r"fracture",
            r"hypotensive trauma",
        ],
        "weight": 0.45,
    },
    "behavioral_health": {
        "patterns": [
            r"suicidal",
            r"homicidal",
            r"psychosis",
            r"overdose",
            r"self harm",
            r"agitation",
        ],
        "weight": 0.40,
    },
    "low_acuity": {
        "patterns": [
            r"medication refill",
            r"minor laceration",
            r"ankle sprain",
            r"sore throat",
            r"ear pain",
            r"rash",
            r"itching",
        ],
        "weight": -0.55,
    },
}


class SentenceTransformerVectorizer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        model_name: str = SEMANTIC_TEXT_MODEL,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        prefer_local_cache: bool = True,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.prefer_local_cache = prefer_local_cache

    def fit(self, x, y=None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            self.model_ = None
            self.fallback_ = HashingVectorizer(n_features=384, alternate_sign=False, norm="l2")
            self.embedding_dim_ = 384
            return self

        if self.prefer_local_cache:
            try:
                self.model_ = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self.model_ = None
                self.fallback_ = HashingVectorizer(n_features=384, alternate_sign=False, norm="l2")
                self.embedding_dim_ = 384
                return self
        else:
            self.model_ = SentenceTransformer(self.model_name)
        probe = self.transform([""])
        self.embedding_dim_ = int(probe.shape[1])
        return self

    def transform(self, x):
        text = normalize_complaint_text(pd.Series(x)).tolist()
        if getattr(self, "model_", None) is None:
            return self.fallback_.transform(text).toarray().astype(np.float32)
        embeddings = self.model_.encode(
            text,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        embedding_dim = getattr(self, "embedding_dim_", 384)
        return np.array([f"semantic_embedding_{index:03d}" for index in range(embedding_dim)], dtype=object)


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, n_complaint_clusters: int = 80, random_state: int = 42):
        self.n_complaint_clusters = n_complaint_clusters
        self.random_state = random_state

    def fit(self, x, y=None):
        featured = add_clinical_features(pd.DataFrame(x).copy())
        text = featured.get(TEXT_COLUMN, pd.Series("", index=featured.index)).fillna("").astype(str)
        self.text_vectorizer_ = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=1600, sublinear_tf=True)
        text_matrix = self.text_vectorizer_.fit_transform(text)
        n_features = text_matrix.shape[1]
        self.use_complaint_model_ = n_features >= 8 and len(featured) >= 20
        self.global_high_acuity_rate_ = 0.4
        self.cluster_high_acuity_rate_ = {}
        self.cluster_entropy_ = {}
        self.distance_median_ = 1.0
        if not self.use_complaint_model_:
            return self

        n_components = max(2, min(24, n_features - 1, len(featured) - 1))
        self.svd_ = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        embedding = self.svd_.fit_transform(text_matrix)
        n_clusters = max(2, min(self.n_complaint_clusters, len(featured) // 15 if len(featured) >= 60 else 4))
        self.kmeans_ = MiniBatchKMeans(n_clusters=n_clusters, random_state=self.random_state, n_init="auto")
        clusters = self.kmeans_.fit_predict(embedding)
        distances = self.kmeans_.transform(embedding).min(axis=1)
        self.distance_median_ = float(np.nanmedian(distances)) if len(distances) else 1.0

        if y is not None:
            y_numeric = pd.to_numeric(pd.Series(y, index=featured.index), errors="coerce")
            high_acuity_threshold = 1 if y_numeric.min(skipna=True) == 0 else 2
            high_acuity = y_numeric.fillna(99) <= high_acuity_threshold
            self.global_high_acuity_rate_ = float(high_acuity.mean())
            cluster_frame = pd.DataFrame({"cluster": clusters, "high": high_acuity.astype(float)})
            grouped = cluster_frame.groupby("cluster")["high"]
            self.cluster_high_acuity_rate_ = grouped.mean().to_dict()
            rates = grouped.mean().clip(1e-6, 1 - 1e-6)
            self.cluster_entropy_ = (-(rates * np.log(rates) + (1 - rates) * np.log(1 - rates)) / np.log(2)).to_dict()
        return self

    def transform(self, x):
        featured = add_clinical_features(pd.DataFrame(x).copy())
        if not getattr(self, "use_complaint_model_", False):
            featured["complaint_semantic_cluster"] = "cluster_unknown"
            featured["complaint_cluster_distance"] = 0.0
            featured["complaint_cluster_high_acuity_rate"] = self.global_high_acuity_rate_
            featured["complaint_cluster_entropy"] = 1.0
            return featured.copy()

        text = featured.get(TEXT_COLUMN, pd.Series("", index=featured.index)).fillna("").astype(str)
        embedding = self.svd_.transform(self.text_vectorizer_.transform(text))
        distances = self.kmeans_.transform(embedding)
        clusters = distances.argmin(axis=1)
        featured["complaint_semantic_cluster"] = pd.Series(clusters, index=featured.index).map(
            lambda value: f"cluster_{int(value):03d}"
        )
        featured["complaint_cluster_distance"] = distances.min(axis=1) / max(self.distance_median_, 1e-6)
        featured["complaint_cluster_high_acuity_rate"] = pd.Series(clusters, index=featured.index).map(
            self.cluster_high_acuity_rate_
        ).fillna(self.global_high_acuity_rate_)
        featured["complaint_cluster_entropy"] = pd.Series(clusters, index=featured.index).map(
            self.cluster_entropy_
        ).fillna(1.0)
        return featured.copy()


def _ontology_match(text: pd.Series, concept: str) -> pd.Series:
    pattern = "|".join(CLINICAL_ONTOLOGY[concept]["patterns"])
    return text.str.contains(pattern, regex=True).astype(float)


def _numeric_series(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").astype(float)


def _arrival_datetime(df: pd.DataFrame) -> pd.Series:
    if "arrival_datetime" not in df.columns:
        return pd.Series(pd.NaT, index=df.index)
    return pd.to_datetime(df["arrival_datetime"], errors="coerce")


def _arrival_dayofweek(df: pd.DataFrame, arrival_dt: pd.Series) -> pd.Series:
    if "arrival_day" not in df.columns:
        return arrival_dt.dt.dayofweek
    normalized = df["arrival_day"].astype(str).str.strip().str.lower()
    day_map = {
        "monday": 0,
        "mon": 0,
        "tuesday": 1,
        "tue": 1,
        "wednesday": 2,
        "wed": 2,
        "thursday": 3,
        "thu": 3,
        "friday": 4,
        "fri": 4,
        "saturday": 5,
        "sat": 5,
        "sunday": 6,
        "sun": 6,
    }
    mapped = normalized.map(day_map)
    mapped = pd.to_numeric(mapped, errors="coerce")
    if arrival_dt.notna().any():
        return mapped.combine_first(arrival_dt.dt.dayofweek)
    return mapped


def _season_from_month(month: pd.Series) -> pd.Series:
    season = pd.Series("unknown", index=month.index, dtype="object")
    season[month.isin([12, 1, 2])] = "winter"
    season[month.isin([3, 4, 5])] = "spring"
    season[month.isin([6, 7, 8])] = "summer"
    season[month.isin([9, 10, 11])] = "fall"
    return season


def _shift_from_hour(hour: pd.Series) -> pd.Series:
    shift = pd.Series("unknown", index=hour.index, dtype="object")
    shift[(hour >= 7) & (hour < 15)] = "day"
    shift[(hour >= 15) & (hour < 23)] = "evening"
    shift[(hour >= 23) | (hour < 7)] = "night"
    return shift


def add_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()

    age = pd.to_numeric(output.get("age"), errors="coerce")
    pain = pd.to_numeric(output.get("pain_score"), errors="coerce")
    heart_rate = pd.to_numeric(output.get("heart_rate"), errors="coerce")
    respiratory_rate = pd.to_numeric(output.get("respiratory_rate"), errors="coerce")
    oxygen = pd.to_numeric(output.get("oxygen_saturation"), errors="coerce")
    systolic_bp = pd.to_numeric(output.get("systolic_bp"), errors="coerce")
    diastolic_bp = pd.to_numeric(output.get("diastolic_bp"), errors="coerce")
    temperature = pd.to_numeric(output.get("temperature_c"), errors="coerce")
    gcs_total = _numeric_series(output, "gcs_total")
    prior_visits = _numeric_series(output, "num_prior_visits")
    prior_admissions = _numeric_series(output, "num_prior_admissions_12m")
    active_medications = _numeric_series(output, "num_active_medications")
    provided_comorbidity_count = _numeric_series(output, "num_comorbidities", np.nan)
    text = normalize_complaint_text(output.get(TEXT_COLUMN, pd.Series("", index=output.index)))
    output[TEXT_COLUMN] = text
    arrival_dt = _arrival_datetime(output)
    arrival_hour = _numeric_series(output, "arrival_hour", np.nan)
    if arrival_dt.notna().any():
        arrival_hour = arrival_hour.combine_first(arrival_dt.dt.hour)
    arrival_dayofweek = _arrival_dayofweek(output, arrival_dt)
    arrival_month = arrival_dt.dt.month

    missing_vital_columns = {
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "heart_rate": heart_rate,
        "respiratory_rate": respiratory_rate,
        "oxygen_saturation": oxygen,
        "temperature_c": temperature,
    }
    for column, values in missing_vital_columns.items():
        output[f"missing_{column}_flag"] = values.isna().astype(float)
    output["missing_pain_flag"] = pain.isna().astype(float)
    output["missing_vital_count"] = sum(values.isna().astype(float) for values in missing_vital_columns.values())

    for column in OPERATIONAL_NUMERIC_COLUMNS:
        output[column] = _numeric_series(output, column).fillna(0)

    output["arrival_hour"] = arrival_hour.fillna(-1).astype(float)
    output["arrival_dayofweek"] = arrival_dayofweek.fillna(-1).astype(float)
    output["arrival_month"] = arrival_month.fillna(-1).astype(float)
    output["arrival_shift"] = _shift_from_hour(arrival_hour)
    output["season"] = _season_from_month(arrival_month)
    output["is_night_shift"] = (output["arrival_shift"] == "night").astype(float)
    output["is_weekend"] = arrival_dayofweek.isin([5, 6]).astype(float)
    output["is_evening_surge"] = ((arrival_hour >= 16) & (arrival_hour <= 22)).astype(float)
    output["is_winter_season"] = (output["season"] == "winter").astype(float)
    output["is_respiratory_season"] = arrival_month.isin([10, 11, 12, 1, 2, 3]).astype(float)
    output["shift_workload_score"] = (
        output["is_evening_surge"] * 0.55
        + output["is_night_shift"] * 0.25
        + output["is_weekend"] * 0.20
        + np.log1p(output["hourly_arrivals"]).clip(0, 4) * 0.18
    )
    output["arrival_congestion_score"] = (
        np.log1p(output["waiting_count"]).clip(0, 5) * 0.35
        + np.log1p(output["ed_occupancy"]).clip(0, 5) * 0.25
        + output["shift_workload_score"]
    )

    output["shock_index"] = heart_rate / systolic_bp.replace(0, np.nan)
    output["pulse_pressure"] = systolic_bp - diastolic_bp
    output["pulse_pressure"] = output["pulse_pressure"].where(output["pulse_pressure"].notna(), systolic_bp - 80)
    output["estimated_map"] = (systolic_bp + 2 * (systolic_bp - output["pulse_pressure"])) / 3
    output["modified_shock_index"] = heart_rate / output["estimated_map"].replace(0, np.nan)
    output["respiratory_shock_index"] = respiratory_rate / systolic_bp.replace(0, np.nan)
    output["oxygen_deficit"] = (100 - oxygen).clip(lower=0)
    output["temperature_deviation"] = (temperature - 37.0).abs()
    output["gcs_risk_score"] = (15 - gcs_total).clip(lower=0, upper=12).fillna(0)
    output["prior_visit_log"] = np.log1p(prior_visits.fillna(0).clip(lower=0))
    output["num_prior_admissions_12m"] = prior_admissions.fillna(0).clip(lower=0)
    output["num_active_medications"] = active_medications.fillna(0).clip(lower=0)
    output["tachycardia_flag"] = (heart_rate >= 120).astype(float)
    output["bradycardia_flag"] = (heart_rate <= 50).astype(float)
    output["tachypnea_flag"] = (respiratory_rate >= 24).astype(float)
    output["severe_tachypnea_flag"] = (respiratory_rate >= 30).astype(float)
    output["hypoxia_flag"] = (oxygen < 92).astype(float)
    output["severe_hypoxia_flag"] = (oxygen < 88).astype(float)
    output["hypotension_flag"] = (systolic_bp < 95).astype(float)
    output["severe_hypotension_flag"] = (systolic_bp < 90).astype(float)
    output["fever_flag"] = (temperature >= 39.0).astype(float)
    output["hypothermia_flag"] = (temperature < 35.5).astype(float)
    output["shock_index_high_flag"] = (output["shock_index"] >= 0.9).astype(float)
    output["narrow_pulse_pressure_flag"] = (output["pulse_pressure"] < 25).astype(float)
    output["severe_pain_flag"] = (pain >= 8).astype(float)
    output["older_adult_flag"] = (age >= 65).astype(float)
    output["pediatric_flag"] = (age < 18).astype(float)
    output["very_old_flag"] = (age >= 80).astype(float)

    output["ontology_resuscitation_flag"] = _ontology_match(text, "resuscitation")
    output["ontology_cardiac_flag"] = _ontology_match(text, "cardiac")
    output["ontology_respiratory_flag"] = _ontology_match(text, "respiratory")
    output["ontology_neurologic_flag"] = _ontology_match(text, "neurologic")
    output["ontology_sepsis_infection_flag"] = _ontology_match(text, "sepsis_infection")
    output["ontology_trauma_flag"] = _ontology_match(text, "trauma")
    output["ontology_behavioral_health_flag"] = _ontology_match(text, "behavioral_health")
    output["ontology_low_acuity_flag"] = _ontology_match(text, "low_acuity")
    output["altered_mental_status_flag"] = text.str.contains(
        r"altered mental status|\bams\b|confusion|unresponsive|loss of consciousness|obtunded|lethargy",
        regex=True,
    ).astype(float)
    output["respiratory_failure_text_flag"] = text.str.contains(
        r"respiratory failure|respiratory arrest|severe respiratory distress|cyanosis|unable to breathe|not breathing",
        regex=True,
    ).astype(float)
    output["severe_cardiac_text_flag"] = text.str.contains(
        r"cardiac arrest|\bstemi\b|\bnstemi\b|crushing chest pain|cardiogenic shock",
        regex=True,
    ).astype(float)
    output["stroke_text_flag"] = text.str.contains(
        r"stroke|facial droop|slurred speech|aphasia|unilateral weakness|weakness on one side",
        regex=True,
    ).astype(float)
    output["fall_complaint_flag"] = text.str.contains(r"\bfall\b|fell|found down", regex=True).astype(float)
    output["weakness_complaint_flag"] = text.str.contains(
        r"weakness|weak|fatigue|malaise|unable to walk",
        regex=True,
    ).astype(float)
    output["dyspnea_complaint_flag"] = text.str.contains(
        r"shortness of breath|dyspnea|\bsob\b|difficulty breathing|wheezing|respiratory distress",
        regex=True,
    ).astype(float)
    output["infection_text_flag"] = text.str.contains(
        r"sepsis|fever|infection|pneumonia|cellulitis|abscess|wound|uti|pyelo|rigors|cough",
        regex=True,
    ).astype(float)
    output["high_risk_pain_location_flag"] = text.str.contains(
        r"chest pain|abdominal pain|headache|back pain|testicular pain|pelvic pain",
        regex=True,
    ).astype(float)
    output["ontology_high_risk_score"] = sum(
        output[f"ontology_{concept}_flag"] * metadata["weight"]
        for concept, metadata in CLINICAL_ONTOLOGY.items()
        if concept != "low_acuity"
    ) + output["ontology_low_acuity_flag"] * CLINICAL_ONTOLOGY["low_acuity"]["weight"]

    output["chest_pain_flag"] = output["ontology_cardiac_flag"]
    output["respiratory_complaint_flag"] = output["ontology_respiratory_flag"]
    output["neuro_complaint_flag"] = output["ontology_neurologic_flag"]
    output["trauma_complaint_flag"] = output["ontology_trauma_flag"]
    output["sepsis_complaint_flag"] = output["ontology_sepsis_infection_flag"]
    output["behavioral_health_flag"] = output["ontology_behavioral_health_flag"]
    output["low_acuity_text_flag"] = output["ontology_low_acuity_flag"]
    output["seasonal_severity_score"] = (
        output["is_respiratory_season"] * 0.30
        + output["is_winter_season"] * 0.20
        + output["ontology_respiratory_flag"] * 0.35
        + output["ontology_sepsis_infection_flag"] * 0.20
    )
    cardiopulmonary_history = (
        _numeric_series(output, "copd").fillna(0)
        + _numeric_series(output, "heart_failure").fillna(0)
        + _numeric_series(output, "coronary_artery_disease").fillna(0)
        + _numeric_series(output, "asthma").fillna(0)
    ).clip(0, 1)
    metabolic_history = (
        _numeric_series(output, "diabetes").fillna(0)
        + _numeric_series(output, "chronic_kidney_disease").fillna(0)
        + _numeric_series(output, "immunosuppressed").fillna(0)
    ).clip(0, 1)
    comorbidity_burden = sum(_numeric_series(output, column).fillna(0) for column in HISTORY_COLUMNS).clip(0, 8)
    comorbidity_burden = provided_comorbidity_count.combine_first(comorbidity_burden).clip(0, 25)

    output["news2_like_score"] = (
        (respiratory_rate <= 8).astype(float) * 3
        + ((respiratory_rate >= 21) & (respiratory_rate <= 24)).astype(float) * 2
        + (respiratory_rate >= 25).astype(float) * 3
        + (oxygen <= 91).astype(float) * 3
        + ((oxygen >= 92) & (oxygen <= 93)).astype(float) * 2
        + ((oxygen >= 94) & (oxygen <= 95)).astype(float)
        + (systolic_bp <= 90).astype(float) * 3
        + ((systolic_bp >= 91) & (systolic_bp <= 100)).astype(float) * 2
        + ((systolic_bp >= 101) & (systolic_bp <= 110)).astype(float)
        + (heart_rate <= 40).astype(float) * 3
        + ((heart_rate >= 41) & (heart_rate <= 50)).astype(float)
        + ((heart_rate >= 91) & (heart_rate <= 110)).astype(float)
        + ((heart_rate >= 111) & (heart_rate <= 130)).astype(float) * 2
        + (heart_rate >= 131).astype(float) * 3
        + (temperature <= 35.0).astype(float) * 3
        + ((temperature >= 35.1) & (temperature <= 36.0)).astype(float)
        + ((temperature >= 38.1) & (temperature <= 39.0)).astype(float)
        + (temperature >= 39.1).astype(float) * 2
    )
    output["qsofa_like_score"] = (
        (respiratory_rate >= 22).astype(float)
        + (systolic_bp <= 100).astype(float)
        + output["ontology_neurologic_flag"]
    )
    output["sirs_like_score"] = (
        ((temperature >= 38.0) | (temperature <= 36.0)).astype(float)
        + ((heart_rate >= 90) | (heart_rate <= 50)).astype(float)
        + (respiratory_rate >= 20).astype(float)
    )
    output["occult_hypoperfusion_score"] = (
        output["shock_index_high_flag"] * 0.80
        + output["narrow_pulse_pressure_flag"] * 0.65
        + (output["estimated_map"] < 65).astype(float) * 0.90
        + output["tachypnea_flag"] * 0.45
        + output["altered_mental_status_flag"] * 0.55
        + output["older_adult_flag"] * output["hypotension_flag"] * 0.35
    )
    output["lactate_risk_proxy"] = (
        output["infection_text_flag"] * 0.25
        + output["occult_hypoperfusion_score"] * 0.45
        + output["qsofa_like_score"] * 0.18
        + output["sirs_like_score"] * 0.10
        + metabolic_history * 0.12
    )
    output["sepsis_soft_score"] = output["infection_text_flag"] * (
        ((temperature >= 38.0) | (temperature <= 36.0)).astype(float)
        + (heart_rate >= 100).astype(float)
        + (respiratory_rate >= 22).astype(float)
        + (systolic_bp <= 100).astype(float)
        + output["altered_mental_status_flag"]
        + output["older_adult_flag"] * 0.5
        + metabolic_history * 0.5
    )
    output["respiratory_distress_score"] = (
        output["severe_hypoxia_flag"] * 1.2
        + output["hypoxia_flag"] * 0.8
        + output["tachypnea_flag"] * 0.7
        + output["severe_tachypnea_flag"] * 0.8
        + output["dyspnea_complaint_flag"] * 0.6
        + cardiopulmonary_history * 0.4
        + (output["oxygen_deficit"] / 12).clip(0, 2)
    )
    output["hidden_shock_score"] = (
        output["shock_index_high_flag"] * 0.8
        + (output["modified_shock_index"] >= 1.3).astype(float) * 0.7
        + output["narrow_pulse_pressure_flag"] * 0.6
        + output["respiratory_shock_index"].clip(0, 0.5) * 1.2
        + output["bradycardia_flag"] * output["hypotension_flag"] * 0.5
    )
    output["cardiopulmonary_risk_score"] = (
        cardiopulmonary_history * 0.8
        + output["ontology_cardiac_flag"] * 0.4
        + output["ontology_respiratory_flag"] * 0.4
        + output["hypoxia_flag"] * 0.5
        + output["shock_index_high_flag"] * 0.35
    )
    output["metabolic_comorbidity_score"] = metabolic_history
    output["comorbidity_burden_score"] = comorbidity_burden
    output["num_comorbidities"] = provided_comorbidity_count.combine_first(comorbidity_burden).fillna(0).clip(lower=0)
    output["polypharmacy_burden_proxy"] = (
        output["comorbidity_burden_score"] * 0.55
        + output["older_adult_flag"] * 0.45
        + cardiopulmonary_history * 0.35
        + metabolic_history * 0.35
        + np.log1p(active_medications.fillna(0).clip(lower=0)) * 0.25
    )
    output["frailty_vulnerability_score"] = (
        output["very_old_flag"] * 1.0
        + output["fall_complaint_flag"] * 0.7
        + output["weakness_complaint_flag"] * 0.6
        + output["altered_mental_status_flag"] * 0.7
        + output["polypharmacy_burden_proxy"] * 0.35
    )
    output["revisit_risk_proxy"] = (
        output["prior_visit_log"] * 0.55
        + np.log1p(prior_admissions.fillna(0).clip(lower=0)) * 0.35
        + output["comorbidity_burden_score"] * 0.20
        + output["behavioral_health_flag"] * 0.20
        + output["low_acuity_text_flag"] * 0.10
    )
    arrival_mode_text = output.get("arrival_mode", pd.Series("", index=output.index)).fillna("").astype(str).str.lower()
    ambulance_flag = arrival_mode_text.str.contains(r"ambulance|ems|rescue|paramedic", regex=True).astype(float)
    output["ambulance_severity_score"] = ambulance_flag * (
        0.40
        + output["hidden_shock_score"] * 0.25
        + output["respiratory_distress_score"] * 0.20
        + output["ontology_high_risk_score"].clip(lower=0) * 0.20
        + output["altered_mental_status_flag"] * 0.35
    )
    output["physician_workload_proxy"] = (
        np.log1p(output["hourly_arrivals"]).clip(0, 4) * 0.35
        + np.log1p(output["waiting_count"]).clip(0, 5) * 0.30
        + np.log1p(output["ed_occupancy"]).clip(0, 5) * 0.25
        + output["is_evening_surge"] * 0.20
        + output["is_night_shift"] * 0.15
    )
    output["age_vital_risk_score"] = output["older_adult_flag"] * (
        output["hypoxia_flag"] + output["tachypnea_flag"] + output["hypotension_flag"] + output["fever_flag"]
    )
    output["pediatric_vital_risk_score"] = output["pediatric_flag"] * (
        (heart_rate >= 140).astype(float) * 0.7
        + (respiratory_rate >= 30).astype(float) * 0.8
        + (oxygen < 94).astype(float)
        + (systolic_bp < 90).astype(float)
        + output["altered_mental_status_flag"] * 0.8
    )
    output["older_adult_comorbidity_score"] = output["older_adult_flag"] * output["comorbidity_burden_score"]
    output["vital_instability_score"] = (
        output["tachycardia_flag"] * 0.7
        + output["bradycardia_flag"] * 0.7
        + output["tachypnea_flag"] * 0.8
        + output["hypoxia_flag"]
        + output["severe_hypoxia_flag"] * 0.6
        + output["hypotension_flag"]
        + output["severe_hypotension_flag"] * 0.6
        + output["fever_flag"] * 0.55
        + output["hypothermia_flag"] * 0.8
        + output["shock_index_high_flag"] * 0.5
        + output["narrow_pulse_pressure_flag"] * 0.35
        + output["severe_pain_flag"] * 0.35
        + output["chest_pain_flag"] * 0.35
        + output["respiratory_complaint_flag"] * 0.35
        + output["neuro_complaint_flag"] * 0.45
        + output["sepsis_complaint_flag"] * 0.45
        + cardiopulmonary_history * 0.25
        + output["news2_like_score"] * 0.08
        + output["qsofa_like_score"] * 0.25
        + output["arrival_congestion_score"] * 0.05
        + output["seasonal_severity_score"] * 0.08
        + output["altered_mental_status_flag"] * 0.65
        + output["respiratory_failure_text_flag"] * 0.90
        + output["severe_cardiac_text_flag"] * 0.90
        + output["stroke_text_flag"] * 0.55
        + output["pediatric_vital_risk_score"] * 0.35
        + output["gcs_risk_score"] * 0.18
        + output["missing_vital_count"] * 0.05
    )
    output["cardio_respiratory_interaction"] = output["cardiopulmonary_risk_score"] * output["respiratory_complaint_flag"]
    output["hypoxia_respiratory_interaction"] = output["hypoxia_flag"] * output["respiratory_complaint_flag"]
    output["shock_hypoxia_interaction"] = output["shock_index_high_flag"] * output["hypoxia_flag"]
    output["pain_cardiac_interaction"] = output["severe_pain_flag"] * output["chest_pain_flag"]
    output["ed_stress_high_acuity_interaction"] = output["arrival_congestion_score"] * (
        output["vital_instability_score"] + output["ontology_high_risk_score"].clip(lower=0)
    )
    output["symptom_cooccurrence_score"] = (
        output["chest_pain_flag"] * output["dyspnea_complaint_flag"] * 0.8
        + output["infection_text_flag"] * output["altered_mental_status_flag"] * 0.9
        + output["fall_complaint_flag"] * output["older_adult_flag"] * 0.6
        + output["weakness_complaint_flag"] * output["hypotension_flag"] * 0.7
        + output["high_risk_pain_location_flag"] * output["severe_pain_flag"] * 0.4
    )
    output["triage_contradiction_score"] = output["low_acuity_text_flag"] * (
        output["hidden_shock_score"]
        + output["respiratory_distress_score"]
        + output["sepsis_soft_score"].clip(0, 4) * 0.25
        + output["altered_mental_status_flag"]
    )
    output["rare_critical_event_score"] = (
        output["respiratory_failure_text_flag"] * 1.5
        + output["severe_cardiac_text_flag"] * 1.5
        + output["stroke_text_flag"] * 0.9
        + output["severe_hypotension_flag"] * 1.0
        + output["severe_hypoxia_flag"] * 1.0
        + output["hypothermia_flag"] * 0.7
    )
    output["queue_priority_score"] = (
        output["vital_instability_score"] * 0.35
        + output["lactate_risk_proxy"] * 0.45
        + output["respiratory_distress_score"] * 0.35
        + output["frailty_vulnerability_score"] * 0.20
        + output["ambulance_severity_score"] * 0.25
        + output["physician_workload_proxy"] * 0.05
    )
    output["night_weekend_risk_score"] = (output["is_night_shift"] + output["is_weekend"]).clip(0, 1) * output[
        "vital_instability_score"
    ]
    output["hybrid_text_risk_score"] = output["ontology_high_risk_score"] + output["vital_instability_score"] * 0.15
    output["derived_age_group"] = pd.cut(
        age,
        bins=[-1, 17, 39, 64, 79, 150],
        labels=["0-17", "18-39", "40-64", "65-79", "80+"],
    ).astype("object")

    return output.copy()


def build_preprocessor(feature_set: str = "full", text_profile: str = "full") -> ColumnTransformer:
    if feature_set == "stable":
        numeric_columns = STABLE_NUMERIC_COLUMNS
        categorical_columns = STABLE_CATEGORICAL_COLUMNS
    elif feature_set == "pruned":
        numeric_columns = PRUNED_NUMERIC_COLUMNS
        categorical_columns = PRUNED_CATEGORICAL_COLUMNS
    else:
        numeric_columns = ALL_NUMERIC_COLUMNS
        categorical_columns = CATEGORICAL_COLUMNS

    if text_profile == "none":
        tfidf_max_features = 0
        tfidf_min_df = 0
        tfidf_ngram_range = (1, 1)
        tfidf_max_df = 1.0
    elif text_profile == "sparse":
        tfidf_max_features = 900
        tfidf_min_df = 10
        tfidf_ngram_range = (1, 2)
        tfidf_max_df = 0.92
    elif text_profile == "simple":
        tfidf_max_features = 600
        tfidf_min_df = 8
        tfidf_ngram_range = (1, 2)
        tfidf_max_df = 0.95
    else:
        tfidf_max_features = 1200
        tfidf_min_df = 3
        tfidf_ngram_range = (1, 3)
        tfidf_max_df = 1.0

    transformers = [
        (
            "num",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("scaler", RobustScaler()),
                ]
            ),
            numeric_columns,
        ),
        (
            "cat",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20 if feature_set == "pruned" else 10)),
                ]
            ),
            categorical_columns,
        ),
    ]
    if text_profile != "none":
        transformers.append(
            (
                "text",
                TfidfVectorizer(
                    ngram_range=tfidf_ngram_range,
                    min_df=tfidf_min_df,
                    max_df=tfidf_max_df,
                    max_features=tfidf_max_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
                ),
                TEXT_COLUMN,
            )
        )
    if text_profile == "full":
        transformers.append(("semantic_text", SentenceTransformerVectorizer(), TEXT_COLUMN))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_legacy_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, ALL_NUMERIC_COLUMNS),
            ("cat", categorical_pipe, CATEGORICAL_COLUMNS),
            (
                "text",
                TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=1200, sublinear_tf=True),
                TEXT_COLUMN,
            ),
            ("semantic_text", SentenceTransformerVectorizer(), TEXT_COLUMN),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
