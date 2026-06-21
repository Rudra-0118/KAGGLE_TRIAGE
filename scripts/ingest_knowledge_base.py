from __future__ import annotations

import argparse
from pathlib import Path

from triagegeist.rag import ClinicalRAGService, HEALTHCARE_EMBEDDING_CANDIDATES


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Index clinical triage knowledge for the RAG assistant.")
    parser.add_argument("--knowledge-path", default="data/knowledge_base", help="Directory or file to ingest.")
    parser.add_argument("--local-store", action="store_true", help="Use the local sklearn vector store instead of Chroma.")
    args = parser.parse_args()

    path = Path(args.knowledge_path)
    if not path.is_absolute():
        path = ROOT / path

    service = ClinicalRAGService.from_defaults(ROOT, prefer_chroma=not args.local_store, seed_knowledge_base=False)
    indexed = service.ingest(path)
    print(f"Indexed {indexed} chunks from {path}")
    print(f"Vector store now contains {service.vector_store.count()} chunks")
    print("Healthcare-aware embedding candidates:")
    for model_name in HEALTHCARE_EMBEDDING_CANDIDATES:
        print(f"- {model_name}")


if __name__ == "__main__":
    main()
