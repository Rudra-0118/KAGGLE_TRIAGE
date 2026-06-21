from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import ACUITY_LABELS, HIGH_ACUITY_ALERT_THRESHOLD
from .modeling import predict_proba_acuity
from .rag import ClinicalRAGService, PatientRAGContext, patient_context_from_frame
from .safety import apply_safety_overrides


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "triagegeist_pipeline.joblib"

app = FastAPI(
    title="Triagegeist Clinical AI Gateway",
    version="0.1.0",
    description=(
        "FastAPI gateway for deterministic triage scoring and advisory retrieval-augmented "
        "clinical intelligence. The sklearn triage pipeline remains authoritative."
    ),
)


class PatientPayload(BaseModel):
    age: float | None = None
    sex: str | None = None
    race_ethnicity: str | None = None
    arrival_mode: str | None = None
    arrival_source: str | None = None
    insurance_type: str | None = None
    pain_score: float | None = None
    heart_rate: float | None = None
    respiratory_rate: float | None = None
    oxygen_saturation: float | None = None
    systolic_bp: float | None = None
    temperature_c: float | None = None
    chief_complaint: str = ""
    hypertension: int = 0
    diabetes: int = 0
    copd: int = 0
    heart_failure: int = 0
    coronary_artery_disease: int = 0
    chronic_kidney_disease: int = 0
    stroke_history: int = 0
    asthma: int = 0
    cancer: int = 0
    immunosuppressed: int = 0
    pregnant: int = 0


class RAGRequest(BaseModel):
    patient: PatientPayload
    predicted_acuity: int | None = Field(default=None, ge=1, le=5)
    high_acuity_probability: float | None = Field(default=None, ge=0, le=1)
    top_k: int = Field(default=5, ge=1, le=10)


class IngestRequest(BaseModel):
    path: str = "data/knowledge_base"


_pipeline = None
_rag_service: ClinicalRAGService | None = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Model artifact not found. Run the training pipeline first.")
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def _get_rag_service() -> ClinicalRAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = ClinicalRAGService.from_defaults(ROOT)
    return _rag_service


def _patient_frame(payload: PatientPayload) -> pd.DataFrame:
    data: dict[str, Any] = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    data["acuity"] = 3
    return pd.DataFrame([data])


@app.get("/health")
async def health() -> dict[str, Any]:
    rag = _get_rag_service()
    return {
        "status": "ok",
        "model_available": MODEL_PATH.exists(),
        "rag_documents": rag.vector_store.count(),
        "authoritative_predictor": "sklearn triage pipeline",
        "rag_role": "advisory evidence retrieval and explainability",
    }


@app.post("/triage/score")
async def score_triage(payload: PatientPayload) -> dict[str, Any]:
    pipeline = _get_pipeline()
    patient = _patient_frame(payload)
    proba = predict_proba_acuity(pipeline, patient)
    ml_pred = proba.argmax(axis=1) + 1
    p_high = proba[:, 0] + proba[:, 1]
    ml_pred[(ml_pred > 2) & (p_high >= HIGH_ACUITY_ALERT_THRESHOLD)] = 2
    hybrid_pred, safety_audit = apply_safety_overrides(patient, ml_pred, proba)
    return {
        "hybrid_acuity": int(hybrid_pred[0]),
        "hybrid_acuity_label": ACUITY_LABELS[int(hybrid_pred[0])],
        "ml_acuity": int(safety_audit["ml_predicted_acuity_before_rules"].iloc[0]),
        "high_acuity_probability": float(p_high[0]),
        "probabilities": {str(index + 1): float(value) for index, value in enumerate(proba[0])},
        "safety_audit": safety_audit.iloc[0].to_dict(),
        "authority": "RAG does not change this prediction.",
    }


@app.post("/rag/query")
async def query_rag(payload: RAGRequest) -> dict[str, Any]:
    patient = _patient_frame(payload.patient)
    context = patient_context_from_frame(
        patient,
        predicted_acuity=payload.predicted_acuity,
        high_acuity_probability=payload.high_acuity_probability,
    )
    response = _get_rag_service().generate(context, top_k=payload.top_k)
    return response.to_dict()


@app.post("/rag/index")
async def index_knowledge_base(payload: IngestRequest) -> dict[str, Any]:
    path = Path(payload.path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Knowledge path not found: {path}")
    count = _get_rag_service().ingest(path)
    return {"indexed_chunks": count, "path": str(path), "total_documents": _get_rag_service().vector_store.count()}


@app.post("/rag/conversation")
async def conversational_retrieval_placeholder(payload: RAGRequest) -> dict[str, Any]:
    response = await query_rag(payload)
    response["conversation_state"] = {
        "status": "placeholder",
        "planned_capabilities": [
            "session-aware retrieval",
            "clinician follow-up questions",
            "temporal patient memory",
            "adaptive query rewriting",
        ],
    }
    return response
