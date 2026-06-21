---
protocol_category: chest pain protocol
patient_risk_type: cardiac
age_group: adult
emergency_severity: high
clinical_tags: chest_pain, cardiac, stemi, hypotension, diaphoresis, high_acuity
---

# Chest Pain and Acute Coronary Syndrome Triage

Chest pain, chest pressure, chest tightness, diaphoresis, syncope, dyspnea, hypotension, or radiation to the jaw, back, or arm should trigger acute coronary syndrome consideration. Triage support should prioritize ECG timing, hemodynamic status, oxygenation, pain severity, aspirin contraindication review if locally protocolized, and rapid clinician assessment. STEMI language, cardiogenic shock, cardiac arrest, persistent severe chest pain, or unstable vital signs represent high-acuity warning patterns.

The RAG assistant should explain that protocol retrieval supports urgent evaluation and does not diagnose myocardial infarction. It should ask for missing onset time, ECG status, prior coronary disease, anticoagulant use, associated dyspnea or syncope, and current perfusion. If the primary ML model predicts a lower acuity despite hypotension, severe pain, diaphoresis, or STEMI terms, this should be surfaced as a model-safety conflict for clinician review rather than an autonomous change in disposition.
