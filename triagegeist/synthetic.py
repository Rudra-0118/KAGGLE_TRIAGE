from __future__ import annotations

import numpy as np
import pandas as pd


COMPLAINTS = {
    "critical": [
        "crushing chest pain with diaphoresis",
        "severe respiratory distress",
        "stroke symptoms facial droop",
        "unresponsive altered mental status",
        "major trauma hypotensive",
        "sepsis fever confusion",
    ],
    "high": [
        "chest pain radiating to arm",
        "shortness of breath",
        "syncope collapse",
        "severe abdominal pain",
        "head injury vomiting",
        "suicidal ideation",
    ],
    "medium": [
        "moderate abdominal pain",
        "fever cough",
        "vomiting dehydration",
        "asthma wheezing",
        "back pain unable to walk",
        "wound infection",
    ],
    "low": [
        "ankle sprain",
        "minor laceration",
        "sore throat",
        "medication refill",
        "rash itching",
        "ear pain",
    ],
}


def _age_group(age: float) -> str:
    if age < 18:
        return "0-17"
    if age < 40:
        return "18-39"
    if age < 65:
        return "40-64"
    if age < 80:
        return "65-79"
    return "80+"


def generate_demo_triage_data(n_rows: int = 8000, random_state: int = 42) -> pd.DataFrame:
    """Create a clinically plausible demo dataset for reproducible pipeline testing.

    The generated data is synthetic and must not be presented as patient data. It is
    intentionally shaped like ED intake data so the notebook can run before a real
    public dataset is connected.
    """

    rng = np.random.default_rng(random_state)

    age = np.clip(rng.gamma(shape=4.0, scale=13.0, size=n_rows), 0, 98).round(0)
    sex = rng.choice(["Female", "Male"], size=n_rows, p=[0.53, 0.47])
    race = rng.choice(
        ["White", "Black", "Hispanic", "Asian", "Other/Unknown"],
        size=n_rows,
        p=[0.48, 0.19, 0.19, 0.08, 0.06],
    )
    arrival_mode = rng.choice(
        ["Walk-in", "Ambulance", "Police", "Transfer"],
        size=n_rows,
        p=[0.64, 0.27, 0.03, 0.06],
    )
    arrival_source = rng.choice(
        ["Home", "Clinic", "Nursing facility", "Other hospital", "Public space"],
        size=n_rows,
        p=[0.70, 0.11, 0.07, 0.07, 0.05],
    )
    start = pd.Timestamp("2025-01-01")
    arrival_offsets = np.sort(rng.integers(0, 365 * 24 * 60, size=n_rows))
    arrival_datetime = start + pd.to_timedelta(arrival_offsets, unit="m")
    arrival_hour = arrival_datetime.hour.to_numpy()
    arrival_dayofweek = arrival_datetime.dayofweek.to_numpy()
    arrival_month = arrival_datetime.month.to_numpy()
    is_night = ((arrival_hour >= 23) | (arrival_hour < 7)).astype(float)
    is_weekend = (arrival_dayofweek >= 5).astype(float)
    is_evening_surge = ((arrival_hour >= 16) & (arrival_hour <= 22)).astype(float)
    is_respiratory_season = np.isin(arrival_month, [10, 11, 12, 1, 2, 3]).astype(float)
    hourly_arrivals = np.clip(rng.poisson(8 + 5 * is_evening_surge + 2 * is_weekend + 2 * is_respiratory_season), 0, 35)
    waiting_count = np.clip(rng.poisson(10 + 1.4 * hourly_arrivals + 5 * is_evening_surge), 0, 80)
    ed_occupancy = np.clip(rng.normal(55 + 1.1 * waiting_count + 6 * is_respiratory_season, 12, n_rows), 10, 160).round(0)

    latent_severity = rng.normal(0, 1, n_rows)
    latent_severity += (age >= 65) * rng.normal(0.55, 0.20, n_rows)
    latent_severity += (age >= 80) * rng.normal(0.55, 0.25, n_rows)
    latent_severity += (arrival_mode == "Ambulance") * rng.normal(1.15, 0.30, n_rows)
    latent_severity += (arrival_source == "Nursing facility") * rng.normal(0.55, 0.20, n_rows)
    latent_severity += (arrival_source == "Other hospital") * rng.normal(0.45, 0.20, n_rows)
    latent_severity += is_night * rng.normal(0.18, 0.08, n_rows)
    latent_severity += is_weekend * rng.normal(0.08, 0.05, n_rows)
    latent_severity += is_respiratory_season * rng.normal(0.12, 0.06, n_rows)
    latent_severity += (waiting_count > 35) * rng.normal(0.08, 0.04, n_rows)

    complaint_band = np.where(
        latent_severity > 2.05,
        "critical",
        np.where(latent_severity > 0.85, "high", np.where(latent_severity > -0.55, "medium", "low")),
    )
    chief_complaint = [rng.choice(COMPLAINTS[band]) for band in complaint_band]
    chief_complaint_array = np.array(chief_complaint)

    heart_rate = np.clip(rng.normal(84 + 13 * latent_severity, 16, n_rows), 42, 178).round(0)
    respiratory_rate = np.clip(rng.normal(17 + 3.8 * latent_severity, 3.2, n_rows), 8, 42).round(0)
    oxygen_saturation = np.clip(rng.normal(97 - 2.3 * latent_severity, 2.0, n_rows), 78, 100).round(0)
    systolic_bp = np.clip(rng.normal(126 - 7.5 * latent_severity + (age >= 65) * 6, 18, n_rows), 65, 225).round(0)
    temperature_c = np.clip(rng.normal(36.9 + 0.25 * latent_severity, 0.65, n_rows), 34.0, 41.5).round(1)
    pain_score = np.clip(rng.normal(4.2 + 1.1 * latent_severity, 2.2, n_rows), 0, 10).round(0)
    older = (age >= 65).astype(float)
    hypertension = rng.binomial(1, np.clip(0.10 + 0.42 * older, 0, 0.75))
    diabetes = rng.binomial(1, np.clip(0.07 + 0.23 * older + 0.04 * (race == "Black") + 0.04 * (race == "Hispanic"), 0, 0.55))
    copd = rng.binomial(1, np.clip(0.03 + 0.15 * older + 0.08 * (chief_complaint_array == "shortness of breath"), 0, 0.45))
    heart_failure = rng.binomial(1, np.clip(0.02 + 0.18 * older + 0.08 * (hypertension == 1), 0, 0.45))
    coronary_artery_disease = rng.binomial(1, np.clip(0.03 + 0.22 * older + 0.08 * (diabetes == 1), 0, 0.55))
    chronic_kidney_disease = rng.binomial(1, np.clip(0.02 + 0.14 * older + 0.08 * (diabetes == 1), 0, 0.35))
    stroke_history = rng.binomial(1, np.clip(0.01 + 0.09 * older + 0.04 * (hypertension == 1), 0, 0.25))
    asthma = rng.binomial(1, np.clip(0.08 + 0.10 * (age < 40), 0, 0.28))
    cancer = rng.binomial(1, np.clip(0.02 + 0.10 * older, 0, 0.25))
    immunosuppressed = rng.binomial(1, np.clip(0.015 + 0.05 * (cancer == 1), 0, 0.20))
    pregnant = rng.binomial(1, np.clip(0.05 * ((sex == "Female") & (age >= 18) & (age <= 45)), 0, 0.12))

    physiological_risk = (
        (heart_rate > 120) * 0.7
        + (heart_rate < 50) * 0.7
        + (respiratory_rate > 24) * 0.8
        + (oxygen_saturation < 92) * 1.0
        + (systolic_bp < 95) * 1.0
        + (temperature_c >= 39.0) * 0.55
        + (temperature_c < 35.5) * 0.8
        + (pain_score >= 8) * 0.35
    )
    history_risk = (
        hypertension * 0.10
        + diabetes * 0.14
        + copd * 0.25
        + heart_failure * 0.34
        + coronary_artery_disease * 0.24
        + chronic_kidney_disease * 0.20
        + stroke_history * 0.22
        + asthma * 0.12
        + cancer * 0.12
        + immunosuppressed * 0.22
        + pregnant * 0.10
    )
    score = latent_severity + physiological_risk + history_risk + rng.normal(0, 0.45, n_rows)

    acuity = np.select(
        [score >= 3.10, score >= 1.65, score >= 0.15, score >= -1.05],
        [1, 2, 3, 4],
        default=5,
    ).astype(int)

    admitted = rng.binomial(1, np.clip(0.07 + 0.22 * (6 - acuity) / 5 + 0.11 * (arrival_mode == "Ambulance"), 0, 0.85))
    icu = rng.binomial(1, np.clip(0.01 + 0.15 * (acuity <= 2) + 0.13 * (acuity == 1), 0, 0.65))
    deterioration = rng.binomial(
        1,
        np.clip(0.015 + 0.11 * (acuity <= 2) + 0.06 * (oxygen_saturation < 92) + 0.05 * (respiratory_rate > 24), 0, 0.55),
    )
    data = pd.DataFrame(
        {
            "age": age.astype(int),
            "age_group": [_age_group(x) for x in age],
            "sex": sex,
            "race_ethnicity": race,
            "arrival_mode": arrival_mode,
            "arrival_source": arrival_source,
            "arrival_datetime": arrival_datetime.astype(str),
            "waiting_count": waiting_count,
            "hourly_arrivals": hourly_arrivals,
            "ed_occupancy": ed_occupancy.astype(int),
            "pain_score": pain_score.astype(int),
            "heart_rate": heart_rate.astype(int),
            "respiratory_rate": respiratory_rate.astype(int),
            "oxygen_saturation": oxygen_saturation.astype(int),
            "systolic_bp": systolic_bp.astype(int),
            "temperature_c": temperature_c,
            "chief_complaint": chief_complaint,
            "acuity": acuity,
            "hypertension": hypertension,
            "diabetes": diabetes,
            "copd": copd,
            "heart_failure": heart_failure,
            "coronary_artery_disease": coronary_artery_disease,
            "chronic_kidney_disease": chronic_kidney_disease,
            "stroke_history": stroke_history,
            "asthma": asthma,
            "cancer": cancer,
            "immunosuppressed": immunosuppressed,
            "pregnant": pregnant,
            "admitted": admitted,
            "icu_transfer": icu,
            "waiting_room_deterioration": deterioration,
            "is_synthetic": 1,
        }
    )

    for column in ["pain_score", "heart_rate", "respiratory_rate", "oxygen_saturation", "systolic_bp", "temperature_c"]:
        mask = rng.random(n_rows) < 0.035
        data.loc[mask, column] = np.nan

    return data
