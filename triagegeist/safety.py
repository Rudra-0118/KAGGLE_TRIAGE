from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TEXT_COLUMN


SAFETY_RULES = [
    ("critical_hypoxia", 1, "oxygen_saturation <= 85"),
    ("severe_hypoxia", 2, "oxygen_saturation < 90"),
    ("severe_hypotension", 1, "systolic_bp < 80"),
    ("hypotension", 2, "systolic_bp < 90"),
    ("respiratory_failure_pattern", 1, "respiratory failure/arrest or not breathing text"),
    ("cardiac_arrest_pattern", 1, "cardiac arrest/STEMI/cardiogenic shock text"),
    ("stroke_pattern", 2, "stroke/facial droop/aphasia/unilateral weakness text"),
    ("altered_mental_status_pattern", 2, "altered mental status/unresponsive/confusion text"),
    ("pediatric_instability", 2, "pediatric patient with abnormal oxygenation, BP, RR, or mental status"),
    ("occult_hypoperfusion", 2, "shock index, narrow pulse pressure, MAP, or mental status suggests occult hypoperfusion"),
    ("sepsis_escalation", 2, "infection complaint with abnormal temperature, RR, BP, HR, or mental status"),
    ("respiratory_distress", 2, "dyspnea complaint with hypoxia or marked tachypnea"),
    ("frailty_instability", 2, "older/frail patient with fall, weakness, confusion, hypotension, or hypoxia"),
    ("low_acuity_contradiction", 2, "low-acuity complaint contradicted by dangerous physiology"),
]


def _contains(text: pd.Series, pattern: str) -> pd.Series:
    return text.str.contains(pattern, regex=True, na=False)


def safety_rule_frame(df: pd.DataFrame) -> pd.DataFrame:
    text = df.get(TEXT_COLUMN, pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
    age = pd.to_numeric(df.get("age"), errors="coerce")
    oxygen = pd.to_numeric(df.get("oxygen_saturation"), errors="coerce")
    sbp = pd.to_numeric(df.get("systolic_bp"), errors="coerce")
    rr = pd.to_numeric(df.get("respiratory_rate"), errors="coerce")
    hr = pd.to_numeric(df.get("heart_rate"), errors="coerce")
    dbp = pd.to_numeric(df.get("diastolic_bp"), errors="coerce")
    temperature = pd.to_numeric(df.get("temperature_c"), errors="coerce")
    pulse_pressure = sbp - dbp
    estimated_map = (sbp + 2 * dbp) / 3
    shock_index = hr / sbp.replace(0, np.nan)

    rules = pd.DataFrame(index=df.index)
    rules["critical_hypoxia"] = oxygen <= 85
    rules["severe_hypoxia"] = oxygen < 90
    rules["severe_hypotension"] = sbp < 80
    rules["hypotension"] = sbp < 90
    rules["respiratory_failure_pattern"] = _contains(
        text,
        r"respiratory failure|respiratory arrest|not breathing|unable to breathe|cyanosis|severe respiratory distress",
    )
    rules["cardiac_arrest_pattern"] = _contains(text, r"cardiac arrest|\bstemi\b|cardiogenic shock|unresponsive arrest")
    rules["stroke_pattern"] = _contains(text, r"stroke|facial droop|aphasia|slurred speech|unilateral weakness")
    rules["altered_mental_status_pattern"] = _contains(text, r"altered mental status|\bams\b|unresponsive|obtunded|confusion")
    rules["pediatric_instability"] = (age < 18) & ((oxygen < 94) | (sbp < 90) | (rr >= 30) | rules["altered_mental_status_pattern"])
    infection_text = _contains(text, r"sepsis|fever|infection|pneumonia|cellulitis|abscess|wound|uti|pyelo|rigors|cough")
    dyspnea_text = _contains(text, r"shortness of breath|dyspnea|\bsob\b|difficulty breathing|wheezing|respiratory distress")
    low_acuity_text = _contains(text, r"medication refill|minor laceration|ankle sprain|sore throat|ear pain|rash|itching")
    frailty_text = _contains(text, r"\bfall\b|fell|found down|weakness|unable to walk|confusion")
    rules["occult_hypoperfusion"] = (
        (shock_index >= 0.9)
        | (pulse_pressure < 25)
        | (estimated_map < 65)
        | ((sbp < 100) & ((rr >= 22) | rules["altered_mental_status_pattern"]))
    )
    rules["sepsis_escalation"] = infection_text & (
        (temperature >= 38.0)
        | (temperature <= 36.0)
        | (hr >= 110)
        | (rr >= 22)
        | (sbp <= 100)
        | rules["altered_mental_status_pattern"]
    )
    rules["respiratory_distress"] = dyspnea_text & ((oxygen < 94) | (rr >= 24) | (hr >= 120))
    rules["frailty_instability"] = (age >= 75) & frailty_text & (
        (oxygen < 94) | (sbp < 105) | (rr >= 22) | rules["altered_mental_status_pattern"]
    )
    rules["low_acuity_contradiction"] = low_acuity_text & (
        rules["occult_hypoperfusion"] | rules["respiratory_distress"] | rules["sepsis_escalation"]
    )
    return rules.fillna(False)


def apply_safety_overrides(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    rules = safety_rule_frame(df)
    rule_targets = {
        "critical_hypoxia": 1,
        "severe_hypoxia": 2,
        "severe_hypotension": 1,
        "hypotension": 2,
        "respiratory_failure_pattern": 1,
        "cardiac_arrest_pattern": 1,
        "stroke_pattern": 2,
        "altered_mental_status_pattern": 2,
        "pediatric_instability": 2,
        "occult_hypoperfusion": 2,
        "sepsis_escalation": 2,
        "respiratory_distress": 2,
        "frailty_instability": 2,
        "low_acuity_contradiction": 2,
    }
    adjusted = np.asarray(y_pred, dtype=int).copy()
    applied_names = []
    suggested_targets = []
    for idx in range(len(adjusted)):
        active = [name for name, active_value in rules.iloc[idx].items() if bool(active_value)]
        if active:
            target = min(rule_targets[name] for name in active)
            adjusted[idx] = min(adjusted[idx], target)
            applied_names.append("; ".join(active))
            suggested_targets.append(target)
        else:
            applied_names.append("")
            suggested_targets.append(pd.NA)
    audit = pd.DataFrame(
        {
            "safety_override_applied": [bool(value) for value in applied_names],
            "safety_rule_names": applied_names,
            "safety_rule_target": suggested_targets,
            "ml_predicted_acuity_before_rules": np.asarray(y_pred, dtype=int),
            "hybrid_predicted_acuity": adjusted,
        },
        index=df.index,
    )
    if y_proba is not None:
        audit["safety_rule_conflict"] = audit["safety_override_applied"] & (np.asarray(y_pred, dtype=int) > audit["hybrid_predicted_acuity"])
        clipped = np.clip(y_proba, 1e-12, 1.0)
        sorted_proba = np.sort(clipped, axis=1)
        audit["selective_prediction_margin"] = sorted_proba[:, -1] - sorted_proba[:, -2]
        audit["selective_prediction_entropy"] = -(clipped * np.log(clipped)).sum(axis=1) / np.log(clipped.shape[1])
        audit["selective_abstention_recommended"] = (
            (audit["selective_prediction_margin"] < 0.12)
            | (audit["selective_prediction_entropy"] >= 0.70)
            | audit["safety_rule_conflict"]
        )
    return adjusted, audit
