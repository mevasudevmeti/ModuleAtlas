import argparse
import json
from pathlib import Path

from app.services.document_chunking import (
    CharacterChunkingConfig,
    TokenChunkingConfig,
    chunk_document,
)
from app.services.document_ingestion import DocumentIngestionService


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect page-preserving PDF chunks as JSON.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--strategy", choices=["character", "token"], default="character")
    parser.add_argument("--chunk-size", type=int, help="Defaults to 800 characters or 128 tokens")
    parser.add_argument("--overlap", type=int, default=0)
    args = parser.parse_args()
    try:
        config_type = TokenChunkingConfig if args.strategy == "token" else CharacterChunkingConfig
        size = args.chunk_size if args.chunk_size is not None else config_type().chunk_size
        config = config_type(chunk_size=size, overlap=args.overlap)
        document = DocumentIngestionService().ingest_pdf(args.pdf)
        chunks = chunk_document(document, config)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "filename": document.filename,
        "strategy": args.strategy,
        "config": config.model_dump(),
        "pages": document.page_count,
        "pages_with_chunks": len({chunk.page_number for chunk in chunks}),
        "chunk_count": len(chunks),
        "chunks": [chunk.model_dump() for chunk in chunks],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
