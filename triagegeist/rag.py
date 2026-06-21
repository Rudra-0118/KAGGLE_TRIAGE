from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import ACUITY_LABELS, HIGH_ACUITY_CLASSES, TEXT_COLUMN
from .safety import safety_rule_frame


DEFAULT_RAG_EMBEDDING_MODEL = os.getenv(
    "TRIAGEGEIST_RAG_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
HEALTHCARE_EMBEDDING_CANDIDATES = [
    "emilyalsentzer/Bio_ClinicalBERT",
    "BAAI/bge-large-en-v1.5",
    "hkunlp/instructor-large",
    "sentence-transformers/all-MiniLM-L6-v2",
]
DEFAULT_COLLECTION_NAME = "triagegeist_clinical_knowledge"
MIN_RETRIEVAL_CONFIDENCE = 0.24


@dataclass(frozen=True)
class ClinicalDocument:
    id: str
    text: str
    source: str
    protocol_category: str
    patient_risk_type: str = "general"
    age_group: str = "all"
    emergency_severity: str = "mixed"
    clinical_tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceChunk:
    id: str
    text: str
    source: str
    protocol_category: str
    patient_risk_type: str
    age_group: str
    emergency_severity: str
    clinical_tags: list[str]
    score: float


@dataclass(frozen=True)
class PatientRAGContext:
    chief_complaint: str
    age: float | None = None
    pain_score: float | None = None
    heart_rate: float | None = None
    respiratory_rate: float | None = None
    oxygen_saturation: float | None = None
    systolic_bp: float | None = None
    temperature_c: float | None = None
    predicted_acuity: int | None = None
    high_acuity_probability: float | None = None
    safety_rules: list[str] = field(default_factory=list)
    comorbidities: list[str] = field(default_factory=list)
    arrival_mode: str | None = None

    @property
    def age_group(self) -> str:
        if self.age is None or math.isnan(float(self.age)):
            return "unknown"
        if self.age < 18:
            return "pediatric"
        if self.age >= 65:
            return "older_adult"
        return "adult"

    @property
    def risk_tags(self) -> list[str]:
        text = self.chief_complaint.lower()
        tags: list[str] = []
        tag_patterns = {
            "chest_pain": r"chest pain|tightness|pressure|stemi|cardiac",
            "respiratory": r"shortness of breath|dyspnea|wheezing|respiratory|hypoxia|cough",
            "stroke": r"stroke|facial droop|aphasia|slurred|unilateral weakness|weakness on one side",
            "sepsis": r"sepsis|fever|infection|rigors|pneumonia|cellulitis",
            "trauma": r"trauma|fall|motor vehicle|fracture|head injury|laceration",
            "behavioral_health": r"suicidal|homicidal|psychosis|overdose|self harm|agitation",
            "altered_mental_status": r"altered mental|confusion|unresponsive|obtunded|ams",
        }
        for tag, pattern in tag_patterns.items():
            if re.search(pattern, text):
                tags.append(tag)
        if self.oxygen_saturation is not None and self.oxygen_saturation < 94:
            tags.append("hypoxia")
        if self.systolic_bp is not None and self.systolic_bp < 90:
            tags.append("hypotension")
        if self.respiratory_rate is not None and self.respiratory_rate >= 24:
            tags.append("tachypnea")
        if self.temperature_c is not None and self.temperature_c >= 38:
            tags.append("fever")
        if self.age_group != "unknown":
            tags.append(self.age_group)
        tags.extend(self.safety_rules)
        return sorted(set(tags))


@dataclass(frozen=True)
class ClinicalRAGResponse:
    status: str
    retrieval_confidence: float
    query: str
    advisory_summary: str
    rationale_points: list[str]
    warning_indicators: list[str]
    missing_information: list[str]
    evidence: list[EvidenceChunk]
    safeguards: list[str]
    audit_id: str

    def to_dict(self) -> dict[str, Any]:
        output = asdict(self)
        output["evidence"] = [asdict(item) for item in self.evidence]
        return output


class VectorStore(Protocol):
    def upsert(self, documents: list[ClinicalDocument]) -> None: ...

    def query(self, query_text: str, top_k: int = 5, metadata: dict[str, Any] | None = None) -> list[EvidenceChunk]: ...

    def count(self) -> int: ...


class ClinicalEmbeddingFunction:
    def __init__(self, model_name: str = DEFAULT_RAG_EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None
        self._fallback = HashingVectorizer(n_features=768, alternate_sign=False, norm="l2")

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                if os.getenv("TRIAGEGEIST_ALLOW_MODEL_DOWNLOAD", "0") == "1":
                    self._model = SentenceTransformer(self.model_name)
                else:
                    self._model = None
        except Exception:
            self._model = None
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self._load_model()
        if model is not None:
            vectors = model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32)
        return self._fallback.transform(texts).toarray().astype(np.float32)

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self.encode(input).tolist()


class ChromaVectorStore:
    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: str = DEFAULT_RAG_EMBEDDING_MODEL,
    ):
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError("ChromaDB is required for ChromaVectorStore. Install chromadb or use LocalVectorStore.") from exc

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.embedding_function = ClinicalEmbeddingFunction(embedding_model)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "domain": "emergency-triage"},
        )

    def upsert(self, documents: list[ClinicalDocument]) -> None:
        if not documents:
            return
        ids = [doc.id for doc in documents]
        texts = [doc.text for doc in documents]
        metadatas = [_metadata_for_chroma(doc) for doc in documents]
        embeddings = self.embedding_function.encode(texts).tolist()
        self.collection.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)

    def query(self, query_text: str, top_k: int = 5, metadata: dict[str, Any] | None = None) -> list[EvidenceChunk]:
        embedding = self.embedding_function.encode([query_text]).tolist()
        result = self.collection.query(
            query_embeddings=embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks: list[EvidenceChunk] = []
        ids = result.get("ids", [[]])[0]
        texts = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for chunk_id, text, item_metadata, distance in zip(ids, texts, metadatas, distances):
            score = max(0.0, 1.0 - float(distance))
            chunks.append(_chunk_from_metadata(chunk_id, text, item_metadata, score))
        return _metadata_rerank(chunks, metadata or {})

    def count(self) -> int:
        return int(self.collection.count())


class LocalVectorStore:
    def __init__(self, persist_path: Path, embedding_model: str = DEFAULT_RAG_EMBEDDING_MODEL):
        self.persist_path = Path(persist_path)
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_function = ClinicalEmbeddingFunction(embedding_model)
        self.documents: list[ClinicalDocument] = []
        self.embeddings = np.zeros((0, 768), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        if not self.persist_path.exists():
            return
        payload = json.loads(self.persist_path.read_text(encoding="utf-8"))
        self.documents = [ClinicalDocument(**item) for item in payload.get("documents", [])]
        self.embeddings = np.asarray(payload.get("embeddings", []), dtype=np.float32)

    def _save(self) -> None:
        payload = {
            "documents": [asdict(doc) for doc in self.documents],
            "embeddings": self.embeddings.tolist(),
        }
        self.persist_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def upsert(self, documents: list[ClinicalDocument]) -> None:
        by_id = {doc.id: doc for doc in self.documents}
        for doc in documents:
            by_id[doc.id] = doc
        self.documents = list(by_id.values())
        self.embeddings = self.embedding_function.encode([doc.text for doc in self.documents])
        self._save()

    def query(self, query_text: str, top_k: int = 5, metadata: dict[str, Any] | None = None) -> list[EvidenceChunk]:
        if not self.documents:
            return []
        query_vector = self.embedding_function.encode([query_text])
        scores = cosine_similarity(query_vector, self.embeddings)[0]
        order = np.argsort(scores)[::-1][: max(top_k * 3, top_k)]
        chunks = [
            EvidenceChunk(
                id=self.documents[index].id,
                text=self.documents[index].text,
                source=self.documents[index].source,
                protocol_category=self.documents[index].protocol_category,
                patient_risk_type=self.documents[index].patient_risk_type,
                age_group=self.documents[index].age_group,
                emergency_severity=self.documents[index].emergency_severity,
                clinical_tags=self.documents[index].clinical_tags,
                score=float(scores[index]),
            )
            for index in order
        ]
        return _metadata_rerank(chunks, metadata or {})[:top_k]

    def count(self) -> int:
        return len(self.documents)


class DocumentIngestor:
    def __init__(self, chunk_words: int = 130, overlap_words: int = 30):
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words

    def ingest_path(self, path: Path) -> list[ClinicalDocument]:
        path = Path(path)
        if path.is_dir():
            documents: list[ClinicalDocument] = []
            for child in sorted(path.rglob("*")):
                if child.suffix.lower() in {".md", ".txt", ".csv"}:
                    documents.extend(self.ingest_path(child))
            return documents
        if path.suffix.lower() == ".csv":
            return self._ingest_csv(path)
        return self._ingest_text_file(path)

    def _ingest_text_file(self, path: Path) -> list[ClinicalDocument]:
        text = path.read_text(encoding="utf-8")
        metadata = _metadata_from_text(text, path)
        body = _strip_front_matter(text)
        return self.chunk_text(body, source=str(path), metadata=metadata)

    def _ingest_csv(self, path: Path) -> list[ClinicalDocument]:
        df = pd.read_csv(path)
        docs: list[ClinicalDocument] = []
        for idx, row in df.iterrows():
            text = str(row.get("text") or row.get("content") or row.get("guidance") or "")
            metadata = {
                "protocol_category": str(row.get("protocol_category", "general")),
                "patient_risk_type": str(row.get("patient_risk_type", "general")),
                "age_group": str(row.get("age_group", "all")),
                "emergency_severity": str(row.get("emergency_severity", "mixed")),
                "clinical_tags": _normalize_tags(row.get("clinical_tags", "")),
            }
            docs.extend(self.chunk_text(text, source=f"{path}#{idx}", metadata=metadata))
        return docs

    def chunk_text(self, text: str, source: str, metadata: dict[str, Any]) -> list[ClinicalDocument]:
        words = re.findall(r"\S+", text)
        if not words:
            return []
        step = max(1, self.chunk_words - self.overlap_words)
        chunks: list[ClinicalDocument] = []
        for start in range(0, len(words), step):
            chunk_words = words[start : start + self.chunk_words]
            if len(chunk_words) < 25 and chunks:
                break
            chunk_text = " ".join(chunk_words)
            chunk_id = _stable_id(f"{source}:{start}:{chunk_text[:120]}")
            chunks.append(
                ClinicalDocument(
                    id=chunk_id,
                    text=chunk_text,
                    source=source,
                    protocol_category=metadata.get("protocol_category", "general"),
                    patient_risk_type=metadata.get("patient_risk_type", "general"),
                    age_group=metadata.get("age_group", "all"),
                    emergency_severity=metadata.get("emergency_severity", "mixed"),
                    clinical_tags=_normalize_tags(metadata.get("clinical_tags", [])),
                )
            )
        return chunks


class ClinicalRAGService:
    def __init__(
        self,
        vector_store: VectorStore,
        audit_log_path: Path | None = None,
        min_confidence: float = MIN_RETRIEVAL_CONFIDENCE,
    ):
        self.vector_store = vector_store
        self.audit_log_path = audit_log_path
        self.min_confidence = min_confidence

    @classmethod
    def from_defaults(
        cls,
        root: Path,
        prefer_chroma: bool = True,
        seed_knowledge_base: bool = True,
    ) -> "ClinicalRAGService":
        root = Path(root)
        index_dir = root / "data" / "rag_index"
        if prefer_chroma:
            try:
                store: VectorStore = ChromaVectorStore(index_dir / "chroma")
            except Exception:
                store = LocalVectorStore(index_dir / "local_vector_store.json")
        else:
            store = LocalVectorStore(index_dir / "local_vector_store.json")
        service = cls(store, audit_log_path=root / "reports" / "rag_audit.jsonl")
        if seed_knowledge_base and service.vector_store.count() == 0:
            service.ingest(root / "data" / "knowledge_base")
        return service

    def ingest(self, path: Path) -> int:
        documents = DocumentIngestor().ingest_path(path)
        self.vector_store.upsert(documents)
        return len(documents)

    def retrieve(self, context: PatientRAGContext, top_k: int = 5) -> list[EvidenceChunk]:
        query = build_triage_query(context)
        metadata = {
            "age_group": context.age_group,
            "risk_tags": context.risk_tags,
            "predicted_acuity": context.predicted_acuity,
        }
        return self.vector_store.query(query, top_k=top_k, metadata=metadata)

    def generate(self, context: PatientRAGContext, top_k: int = 5) -> ClinicalRAGResponse:
        query = build_triage_query(context)
        evidence = self.retrieve(context, top_k=top_k)
        confidence = _retrieval_confidence(evidence)
        status = "grounded" if evidence and confidence >= self.min_confidence else "insufficient_evidence"
        warning_indicators = _warning_indicators(context)
        missing_information = _missing_information(context)
        rationale = _rationale_points(context, evidence, status)
        advisory_summary = _advisory_summary(context, status, confidence, evidence, warning_indicators)
        safeguards = [
            "Advisory retrieval layer only; sklearn triage pipeline remains authoritative.",
            "No autonomous diagnosis or downgrade is produced by RAG.",
            "Guidance is limited to retrieved evidence and visible citations.",
            "Clinician review is required before operational action.",
        ]
        audit_id = _stable_id(f"{datetime.now(timezone.utc).isoformat()}:{query}:{confidence}")
        response = ClinicalRAGResponse(
            status=status,
            retrieval_confidence=confidence,
            query=query,
            advisory_summary=advisory_summary,
            rationale_points=rationale,
            warning_indicators=warning_indicators,
            missing_information=missing_information,
            evidence=evidence,
            safeguards=safeguards,
            audit_id=audit_id,
        )
        self._audit(context, response)
        return response

    def _audit(self, context: PatientRAGContext, response: ClinicalRAGResponse) -> None:
        if self.audit_log_path is None:
            return
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "context": asdict(context),
            "response": response.to_dict(),
        }
        with self.audit_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def patient_context_from_frame(
    patient: pd.DataFrame,
    predicted_acuity: int | None = None,
    high_acuity_probability: float | None = None,
) -> PatientRAGContext:
    row = patient.iloc[0]
    rules = safety_rule_frame(patient).iloc[0]
    active_rules = [name for name, value in rules.items() if bool(value)]
    comorbidities = [
        column
        for column in [
            "hypertension",
            "diabetes",
            "copd",
            "heart_failure",
            "coronary_artery_disease",
            "chronic_kidney_disease",
            "stroke_history",
            "asthma",
            "cancer",
            "immunosuppressed",
            "pregnant",
        ]
        if bool(row.get(column, 0))
    ]
    return PatientRAGContext(
        chief_complaint=str(row.get(TEXT_COLUMN, "")),
        age=_optional_float(row.get("age")),
        pain_score=_optional_float(row.get("pain_score")),
        heart_rate=_optional_float(row.get("heart_rate")),
        respiratory_rate=_optional_float(row.get("respiratory_rate")),
        oxygen_saturation=_optional_float(row.get("oxygen_saturation")),
        systolic_bp=_optional_float(row.get("systolic_bp")),
        temperature_c=_optional_float(row.get("temperature_c")),
        predicted_acuity=predicted_acuity,
        high_acuity_probability=high_acuity_probability,
        safety_rules=active_rules,
        comorbidities=comorbidities,
        arrival_mode=str(row.get("arrival_mode", "")) or None,
    )


def build_triage_query(context: PatientRAGContext) -> str:
    parts = [
        f"chief complaint: {context.chief_complaint}",
        f"age group: {context.age_group}",
        f"risk tags: {', '.join(context.risk_tags) or 'none'}",
    ]
    vitals = {
        "heart rate": context.heart_rate,
        "respiratory rate": context.respiratory_rate,
        "oxygen saturation": context.oxygen_saturation,
        "systolic blood pressure": context.systolic_bp,
        "temperature c": context.temperature_c,
        "pain score": context.pain_score,
    }
    parts.append("vitals: " + ", ".join(f"{key} {value}" for key, value in vitals.items() if value is not None))
    if context.predicted_acuity:
        label = ACUITY_LABELS.get(context.predicted_acuity, "unknown")
        parts.append(f"model acuity: {context.predicted_acuity} {label}")
    if context.high_acuity_probability is not None:
        parts.append(f"high acuity probability: {context.high_acuity_probability:.2f}")
    if context.comorbidities:
        parts.append(f"comorbidities: {', '.join(context.comorbidities)}")
    return " | ".join(parts)


def _metadata_for_chroma(doc: ClinicalDocument) -> dict[str, Any]:
    metadata = asdict(doc)
    metadata.pop("id", None)
    metadata.pop("text", None)
    metadata["clinical_tags"] = ",".join(doc.clinical_tags)
    return metadata


def _chunk_from_metadata(chunk_id: str, text: str, metadata: dict[str, Any], score: float) -> EvidenceChunk:
    return EvidenceChunk(
        id=chunk_id,
        text=text,
        source=str(metadata.get("source", "")),
        protocol_category=str(metadata.get("protocol_category", "general")),
        patient_risk_type=str(metadata.get("patient_risk_type", "general")),
        age_group=str(metadata.get("age_group", "all")),
        emergency_severity=str(metadata.get("emergency_severity", "mixed")),
        clinical_tags=_normalize_tags(metadata.get("clinical_tags", "")),
        score=score,
    )


def _metadata_rerank(chunks: list[EvidenceChunk], metadata: dict[str, Any]) -> list[EvidenceChunk]:
    age_group = metadata.get("age_group")
    risk_tags = set(metadata.get("risk_tags") or [])
    reranked: list[EvidenceChunk] = []
    for chunk in chunks:
        boost = 0.0
        if chunk.age_group in {"all", age_group}:
            boost += 0.04
        elif age_group not in {None, "unknown"} and chunk.age_group not in {"all", age_group}:
            boost -= 0.16
        boost += min(0.12, 0.025 * len(risk_tags.intersection(chunk.clinical_tags)))
        if metadata.get("predicted_acuity") in HIGH_ACUITY_CLASSES and chunk.emergency_severity in {"high", "critical"}:
            boost += 0.04
        reranked.append(
            EvidenceChunk(
                **{
                    **asdict(chunk),
                    "score": min(1.0, chunk.score + boost),
                }
            )
        )
    return sorted(reranked, key=lambda item: item.score, reverse=True)


def _retrieval_confidence(evidence: list[EvidenceChunk]) -> float:
    if not evidence:
        return 0.0
    top_scores = [item.score for item in evidence[:3]]
    return float(np.clip(np.mean(top_scores), 0.0, 1.0))


def _warning_indicators(context: PatientRAGContext) -> list[str]:
    warnings: list[str] = []
    if context.oxygen_saturation is not None and context.oxygen_saturation < 90:
        warnings.append("Severe hypoxia pattern present.")
    elif context.oxygen_saturation is not None and context.oxygen_saturation < 94:
        warnings.append("Low oxygen saturation may require respiratory escalation review.")
    if context.systolic_bp is not None and context.systolic_bp < 90:
        warnings.append("Hypotension pattern present.")
    if context.respiratory_rate is not None and context.respiratory_rate >= 30:
        warnings.append("Severe tachypnea pattern present.")
    if context.temperature_c is not None and context.temperature_c >= 38 and "sepsis" in context.risk_tags:
        warnings.append("Fever plus infection language supports sepsis screening.")
    if context.age_group == "pediatric" and {"hypoxia", "tachypnea"}.intersection(context.risk_tags):
        warnings.append("Pediatric respiratory instability requires low threshold for escalation.")
    if context.safety_rules:
        warnings.append("Escalation-only safety rules activated: " + ", ".join(context.safety_rules))
    return warnings


def _missing_information(context: PatientRAGContext) -> list[str]:
    missing = []
    if not context.chief_complaint.strip():
        missing.append("Clarify chief complaint and symptom onset.")
    if context.oxygen_saturation is None:
        missing.append("Oxygen saturation is unavailable.")
    if context.systolic_bp is None:
        missing.append("Blood pressure is unavailable.")
    if "chest_pain" in context.risk_tags:
        missing.extend(["Chest pain onset/time course.", "ECG status and cardiac risk factors."])
    if "stroke" in context.risk_tags:
        missing.extend(["Last known well time.", "Focused neurologic deficit screen."])
    if "sepsis" in context.risk_tags:
        missing.extend(["Infection source, mental status, and perfusion assessment."])
    return list(dict.fromkeys(missing))


def _rationale_points(context: PatientRAGContext, evidence: list[EvidenceChunk], status: str) -> list[str]:
    if status != "grounded":
        return ["Retrieved evidence was below confidence threshold; do not synthesize protocol-specific rationale."]
    points = []
    if context.predicted_acuity:
        points.append(
            f"Primary model output remains acuity {context.predicted_acuity}: {ACUITY_LABELS.get(context.predicted_acuity, 'unknown')}."
        )
    if context.risk_tags:
        points.append("Retrieval emphasized: " + ", ".join(context.risk_tags[:8]) + ".")
    categories = sorted({item.protocol_category for item in evidence[:3]})
    if categories:
        points.append("Top evidence categories: " + ", ".join(categories) + ".")
    return points


def _advisory_summary(
    context: PatientRAGContext,
    status: str,
    confidence: float,
    evidence: list[EvidenceChunk],
    warning_indicators: list[str],
) -> str:
    if status != "grounded":
        return (
            "Insufficient retrieval confidence for protocol-specific guidance. Use the deterministic triage model, "
            "safety-rule audit, and clinician assessment; consider adding or indexing relevant local protocols."
        )
    severity = "high-acuity" if context.predicted_acuity in HIGH_ACUITY_CLASSES else "triage"
    source_count = len({item.source for item in evidence})
    warning_note = " Active warning indicators are present." if warning_indicators else ""
    return (
        f"Retrieved {source_count} relevant evidence source(s) for {severity} review with confidence {confidence:.2f}. "
        f"The RAG layer supports explanation and protocol lookup only; it does not alter the acuity prediction."
        f"{warning_note}"
    )


def _metadata_from_text(text: str, path: Path) -> dict[str, Any]:
    metadata = {
        "protocol_category": path.stem.replace("_", " "),
        "patient_risk_type": "general",
        "age_group": "all",
        "emergency_severity": "mixed",
        "clinical_tags": [],
    }
    match = re.match(r"^---\s*(.*?)\s*---", text, flags=re.DOTALL)
    if not match:
        return metadata
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key == "clinical_tags":
            metadata[key] = _normalize_tags(value)
        else:
            metadata[key] = value
    return metadata


def _strip_front_matter(text: str) -> str:
    return re.sub(r"^---\s*.*?\s*---", "", text, flags=re.DOTALL).strip()


def _normalize_tags(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in re.split(r"[,;|]", str(value)) if item.strip()]


def _stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def _optional_float(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None
