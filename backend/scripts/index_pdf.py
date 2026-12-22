import argparse
import sys
from pathlib import Path

from app.models.document import DocumentMetadata
from app.services.document_chunking import TokenChunkingConfig
from app.services.indexing import index_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a local PDF in PostgreSQL using MiniLM.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--module")
    parser.add_argument("--week")
    parser.add_argument("--title")
    parser.add_argument("--document-type")
    parser.add_argument("--chunk-size", type=int, default=TokenChunkingConfig().chunk_size)
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--replace", action="store_true", help="Rebuild this fingerprint atomically")
    args = parser.parse_args()
    metadata = DocumentMetadata(
        module=args.module, week=args.week, title=args.title, document_type=args.document_type
    )
    try:
        config = TokenChunkingConfig(chunk_size=args.chunk_size, overlap=args.overlap)
        report = index_pdf(args.pdf, metadata, config, replace=args.replace)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Indexing failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
