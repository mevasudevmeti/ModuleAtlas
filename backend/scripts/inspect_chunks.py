import argparse
import json
from pathlib import Path


from app.services.document_chunking import CharacterChunkingConfig, chunk_document
from app.services.document_ingestion import DocumentIngestionService


def main() -> None:
    defaults = CharacterChunkingConfig()
    parser = argparse.ArgumentParser(description="Inspect page-preserving PDF chunks as JSON.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--chunk-size", type=int, default=defaults.chunk_size)
    parser.add_argument("--overlap", type=int, default=defaults.overlap)
    args = parser.parse_args()
    try:
        config = CharacterChunkingConfig(chunk_size=args.chunk_size, overlap=args.overlap)
        document = DocumentIngestionService().ingest_pdf(args.pdf)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    chunks = chunk_document(document, config)
    print(json.dumps({
        "filename": document.filename,
        "config": config.model_dump(),
        "pages": document.page_count,
        "pages_with_chunks": len({chunk.page_number for chunk in chunks}),
        "chunk_count": len(chunks),
        "chunks": [chunk.model_dump() for chunk in chunks],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
