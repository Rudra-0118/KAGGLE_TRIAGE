from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

from triagegeist.config import ACUITY_LABELS, HIGH_ACUITY_ALERT_THRESHOLD
from triagegeist.modeling import predict_proba_acuity
from triagegeist.rag import ClinicalRAGService, patient_context_from_frame
from triagegeist.safety import apply_safety_overrides


MODEL_PATH = ROOT / "models" / "triagegeist_pipeline.joblib"


def prediction_entropy(proba: np.ndarray) -> float:
    clipped = np.clip(proba, 1e-12, 1.0)
    return float(-(clipped * np.log(clipped)).sum() / np.log(len(clipped)))


def score_patients(pipeline, patients: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    proba = predict_proba_acuity(pipeline, patients)
    ml_pred = proba.argmax(axis=1) + 1
    p_high = proba[:, 0] + proba[:, 1]
    ml_pred[(ml_pred > 2) & (p_high >= HIGH_ACUITY_ALERT_THRESHOLD)] = 2
    hybrid_pred, safety_audit = apply_safety_overrides(patients, ml_pred, proba)
    return hybrid_pred, proba, safety_audit


@st.cache_resource(show_spinner=False)
def load_rag_service() -> ClinicalRAGService:
    return ClinicalRAGService.from_defaults(ROOT)


def render_clinical_intelligence(patient: pd.DataFrame, predicted_acuity: int, p_high: float) -> None:
    st.subheader("Clinical Intelligence Assistant")
    st.caption("Evidence-aware retrieval and explanation support. Advisory only; it cannot change the triage prediction.")
    with st.spinner("Retrieving protocol evidence..."):
        context = patient_context_from_frame(
            patient,
            predicted_acuity=predicted_acuity,
            high_acuity_probability=p_high,
        )
        response = load_rag_service().generate(context, top_k=5)

    status_label = "Grounded evidence" if response.status == "grounded" else "Insufficient evidence"
    c1, c2, c3 = st.columns([0.8, 0.8, 1.4])
    c1.metric("Retrieval state", status_label)
    c2.metric("Retrieval confidence", f"{response.retrieval_confidence:.2f}")
    c3.code(response.audit_id, language="text")

    if response.status == "grounded":
        st.success(response.advisory_summary)
    else:
        st.warning(response.advisory_summary)

    alert_col, rationale_col = st.columns([1, 1])
    with alert_col:
        st.markdown("#### Contextual Alerts")
        if response.warning_indicators:
            for item in response.warning_indicators:
                st.warning(item)
        else:
            st.info("No additional warning indicators retrieved from the current context.")
    with rationale_col:
        st.markdown("#### Reasoning Trace")
        for item in response.rationale_points:
            st.write(f"- {item}")
        if response.missing_information:
            st.markdown("#### Missing Information")
            for item in response.missing_information:
                st.write(f"- {item}")

    st.markdown("#### Retrieved Guideline Cards")
    if not response.evidence:
        st.info("No evidence cards were retrieved. Index local protocols or broaden the patient context.")
    for index, item in enumerate(response.evidence, start=1):
        with st.expander(
            f"{index}. {item.protocol_category.title()} | {item.source} | score {item.score:.2f}",
            expanded=index <= 2,
        ):
            meta = pd.DataFrame(
                [
                    {
                        "risk_type": item.patient_risk_type,
                        "age_group": item.age_group,
                        "severity": item.emergency_severity,
                        "tags": ", ".join(item.clinical_tags),
                    }
                ]
            )
            st.dataframe(meta, use_container_width=True, hide_index=True)
            st.write(item.text)

    with st.expander("Safety Guardrails", expanded=False):
        for item in response.safeguards:
            st.write(f"- {item}")


st.set_page_config(page_title="Triagegeist", layout="wide")
st.title("Triagegeist")
st.caption("Deterministic triage ML + escalation-only safety rules + advisory evidence-aware clinical intelligence.")

if not MODEL_PATH.exists():
    st.warning("Model artifact not found. Run the training pipeline first.")
    st.code("python scripts/run_pipeline.py --train-data data/raw/ed2021-spss.sav --model catboost --cv-folds 3 --calibrate-proba --tune-high-acuity-threshold --tune-pediatric-threshold")
    st.stop()

pipeline = joblib.load(MODEL_PATH)
tabs = st.tabs(["Single Patient", "Clinical Intelligence", "Queue View", "Model Notes"])

with tabs[0]:
    left, right = st.columns([0.9, 1.1])
    with left:
        age = st.slider("Age", 0, 100, 58)
        sex = st.selectbox("Sex", ["Female", "Male"])
        race = st.selectbox("Race / ethnicity", ["White", "Black", "Hispanic", "Asian", "Other/Unknown"])
        arrival_mode = st.selectbox("Arrival mode", ["Walk-in", "Ambulance", "Police", "Transfer"], index=1)
        arrival_source = st.selectbox("Arrival source", ["Home", "Clinic", "Nursing facility", "Other hospital", "Public space"])
        insurance_type = st.selectbox("Insurance", ["Private", "Medicare", "Medicaid", "Self-pay", "Other/Unknown"])
        chief_complaint = st.text_area("Chief complaint", "shortness of breath and chest tightness")
    with right:
        pain_score = st.slider("Pain score", 0, 10, 6)
        heart_rate = st.slider("Heart rate", 35, 190, 118)
        respiratory_rate = st.slider("Respiratory rate", 6, 45, 25)
        oxygen_saturation = st.slider("Oxygen saturation", 70, 100, 91)
        systolic_bp = st.slider("Systolic blood pressure", 60, 240, 102)
        temperature_c = st.slider("Temperature C", 34.0, 42.0, 38.4, step=0.1)

    with st.expander("Comorbidity and pregnancy flags", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        hypertension = c1.checkbox("Hypertension")
        diabetes = c1.checkbox("Diabetes")
        copd = c1.checkbox("COPD")
        heart_failure = c2.checkbox("Heart failure")
        coronary_artery_disease = c2.checkbox("Coronary artery disease")
        chronic_kidney_disease = c2.checkbox("Chronic kidney disease")
        stroke_history = c3.checkbox("Prior stroke")
        asthma = c3.checkbox("Asthma")
        cancer = c3.checkbox("Cancer")
        immunosuppressed = c4.checkbox("Immunosuppressed")
        pregnant = c4.checkbox("Pregnant")

    patient = pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex,
                "race_ethnicity": race,
                "arrival_mode": arrival_mode,
                "arrival_source": arrival_source,
                "insurance_type": insurance_type,
                "pain_score": pain_score,
                "heart_rate": heart_rate,
                "respiratory_rate": respiratory_rate,
                "oxygen_saturation": oxygen_saturation,
                "systolic_bp": systolic_bp,
                "temperature_c": temperature_c,
                "chief_complaint": chief_complaint,
                "hypertension": int(hypertension),
                "diabetes": int(diabetes),
                "copd": int(copd),
                "heart_failure": int(heart_failure),
                "coronary_artery_disease": int(coronary_artery_disease),
                "chronic_kidney_disease": int(chronic_kidney_disease),
                "stroke_history": int(stroke_history),
                "asthma": int(asthma),
                "cancer": int(cancer),
                "immunosuppressed": int(immunosuppressed),
                "pregnant": int(pregnant),
                "acuity": 3,
            }
        ]
    )

    hybrid_pred, proba_matrix, safety_audit = score_patients(pipeline, patient)
    proba = proba_matrix[0]
    p_high = float(proba[0] + proba[1])
    entropy = prediction_entropy(proba)
    confidence = float(proba.max())
    review_trigger = bool((confidence < 0.45) or (entropy >= 0.70) or (0.30 <= p_high <= 0.60) or safety_audit["safety_override_applied"].iloc[0])
    ml_acuity = int(safety_audit["ml_predicted_acuity_before_rules"].iloc[0])
    hybrid_acuity = int(hybrid_pred[0])

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hybrid acuity", f"{hybrid_acuity}: {ACUITY_LABELS[hybrid_acuity]}")
    m2.metric("ML acuity", f"{ml_acuity}: {ACUITY_LABELS[ml_acuity]}")
    m3.metric("High-acuity probability", f"{p_high:.1%}")
    m4.metric("Entropy", f"{entropy:.2f}")

    probability_df = pd.DataFrame({"acuity": [f"{i}: {ACUITY_LABELS[i]}" for i in [1, 2, 3, 4, 5]], "probability": proba})
    st.bar_chart(probability_df.set_index("acuity"))

    if safety_audit["safety_override_applied"].iloc[0]:
        st.error("Safety override escalated this case: " + safety_audit["safety_rule_names"].iloc[0])
    elif p_high >= 0.45:
        st.warning("Second-look alert: elevated probability of high-acuity presentation.")
    else:
        st.info("No high-acuity alert from the prototype model. Clinician judgment remains primary.")

    if review_trigger:
        st.warning("Clinician review trigger: low confidence, high entropy, near-threshold risk, or safety-rule activation.")

    with st.expander("Safety rule audit", expanded=True):
        st.dataframe(safety_audit.T, use_container_width=True)

    st.divider()
    render_clinical_intelligence(patient, hybrid_acuity, p_high)

with tabs[1]:
    st.subheader("Evidence-Aware Reasoning Layer")
    st.markdown(
        """
        The RAG layer retrieves protocol context for the active patient, exposes its evidence, and gives clinicians
        transparent rationale support. It is deliberately separate from the deterministic acuity engine.
        """
    )
    render_clinical_intelligence(patient, hybrid_acuity, p_high)

    with st.expander("RAG Architecture Placeholders", expanded=False):
        st.write("- Conversational retrieval with clinician follow-up questions")
        st.write("- Temporal patient memory for longitudinal ED course review")
        st.write("- Multimodal protocol ingestion for PDFs, images, and scanned manuals")
        st.write("- Clinician feedback loops for relevance and safety review")
        st.write("- Retrieval analytics and audit dashboards")
        st.write("- Adaptive query rewriting before vector search")

with tabs[2]:
    st.subheader("Queue Prioritization Mockup")
    demo = pd.DataFrame(
        [
            {
                "patient_id": "Chest pain unstable",
                "age": 64,
                "sex": "Male",
                "race_ethnicity": "White",
                "arrival_mode": "Ambulance",
                "arrival_source": "Home",
                "insurance_type": "Medicare",
                "chief_complaint": "crushing chest pain, diaphoresis",
                "pain_score": 9,
                "heart_rate": 128,
                "respiratory_rate": 24,
                "oxygen_saturation": 95,
                "systolic_bp": 88,
                "temperature_c": 37.1,
                "acuity": 3,
            },
            {
                "patient_id": "Pediatric dyspnea",
                "age": 6,
                "sex": "Female",
                "race_ethnicity": "Other/Unknown",
                "arrival_mode": "Walk-in",
                "arrival_source": "Home",
                "insurance_type": "Medicaid",
                "chief_complaint": "severe respiratory distress",
                "pain_score": 3,
                "heart_rate": 144,
                "respiratory_rate": 34,
                "oxygen_saturation": 91,
                "systolic_bp": 92,
                "temperature_c": 38.0,
                "acuity": 3,
            },
            {
                "patient_id": "Minor ankle injury",
                "age": 32,
                "sex": "Male",
                "race_ethnicity": "Black",
                "arrival_mode": "Walk-in",
                "arrival_source": "Public space",
                "insurance_type": "Private",
                "chief_complaint": "ankle sprain",
                "pain_score": 5,
                "heart_rate": 78,
                "respiratory_rate": 16,
                "oxygen_saturation": 99,
                "systolic_bp": 126,
                "temperature_c": 36.8,
                "acuity": 3,
            },
        ]
    ).fillna(0)
    queue_pred, queue_proba, queue_rules = score_patients(pipeline, demo)
    queue_view = demo[["patient_id", "age", "chief_complaint", "oxygen_saturation", "systolic_bp"]].copy()
    queue_view["hybrid_acuity"] = queue_pred
    queue_view["p_high_acuity"] = queue_proba[:, 0] + queue_proba[:, 1]
    queue_view["entropy"] = [prediction_entropy(row) for row in queue_proba]
    queue_view["safety_rules"] = queue_rules["safety_rule_names"].values
    queue_view = queue_view.sort_values(["hybrid_acuity", "p_high_acuity"], ascending=[True, False])
    st.dataframe(queue_view, use_container_width=True, hide_index=True)

with tabs[3]:
    st.markdown(
        """
        ### Clinical AI Design Notes

        - The ML model estimates acuity from arrival-time features only.
        - Safety rules are escalation-only and cannot downgrade a patient.
        - The RAG layer is an advisory evidence retrieval system, not a diagnosis engine.
        - Retrieved guideline cards must be reviewed by a clinician before operational action.
        - Entropy and confidence create clinician review triggers for uncertain cases.
        - The queue view demonstrates prioritization logic, not production scheduling.
        - This is a research prototype for audit and human-AI collaboration.
        """
    )
