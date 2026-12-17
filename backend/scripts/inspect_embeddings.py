import argparse
import json
from pathlib import Path

from app.services.document_chunking import TokenChunkingConfig, chunk_document
from app.services.document_ingestion import DocumentIngestionService
from app.services.embeddings.factory import create_embedding_service


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local PDF and query embeddings.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--query", required=True)
    args = parser.parse_args()
    try:
        service = create_embedding_service()
        document = DocumentIngestionService().ingest_pdf(args.pdf)
        chunks = chunk_document(document, TokenChunkingConfig())
        if not chunks:
            parser.error("The PDF has no embeddable text")
        query = service.embed(args.query)
        passages = service.embed_batch([chunk.text for chunk in chunks])
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(json.dumps({
        "filename": document.filename,
        "pages": document.page_count,
        "chunk_vectors": len(passages.vectors),
        "query_vectors": len(query.vectors),
        "model": passages.model,
        "revision": passages.revision,
        "dimensions": passages.dimensions,
        "preprocessing": passages.preprocessing,
        "query_latency_ms": round(query.latency_ms, 2),
        "batch_latency_ms": round(passages.latency_ms, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
