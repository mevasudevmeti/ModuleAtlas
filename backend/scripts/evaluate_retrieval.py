import argparse
import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.core.config import get_settings
from app.models.document import DocumentMetadata
from app.schemas.search import SearchRequest
from app.services.document_chunking import CharacterChunkingConfig, TokenChunkingConfig, chunk_document
from app.services.document_ingestion import DocumentIngestionService
from app.services.embeddings.factory import create_embedding_service
from app.services.knowledge_store import KnowledgeStore
from app.services.retrieval import HYBRID_DEPTH, RRF_CONSTANT, retrieve
from scripts.migrate import migrate
from scripts.retrieval_metrics import Dataset, score_pages

DATASETS = Path(__file__).resolve().parents[2] / "research/evaluation/retrieval"
STRATEGIES = ("keyword", "vector", "hybrid")


def load_dataset(path, split, allow_provisional):
    data = path.read_bytes()
    dataset = Dataset.model_validate_json(data)
    if dataset.split != split:
        raise ValueError("Dataset split does not match the requested split")
    if dataset.review_status != "reviewed" and (split == "holdout" or not allow_provisional):
        raise ValueError("Human review required. Use --allow-provisional for development smoke tests only.")
    if split == "holdout":
        development = Dataset.model_validate_json((DATASETS / "development.json").read_bytes())
        dev_ids = {q.id for q in development.questions}
        dev_texts = {q.question.casefold() for q in development.questions}
        if any(q.id in dev_ids or q.question.casefold() in dev_texts for q in dataset.questions):
            raise ValueError("Holdout overlaps the development questions")
    return dataset, hashlib.sha256(data).hexdigest()


def load_documents(dataset, directory):
    documents = {}
    for source in dataset.documents:
        path = directory / source.filename
        doc = DocumentIngestionService().ingest_pdf(path, DocumentMetadata(module=source.module))
        if doc.sha256 != source.sha256:
            raise ValueError(f"Source fingerprint mismatch for {source.filename}")
        documents[source.filename] = doc
    for question in dataset.questions:
        for evidence in question.evidence:
            if evidence.page > documents[evidence.document].page_count:
                raise ValueError(f"Page outside document in {question.id}")
    return documents


@contextmanager
def isolated_store():
    url = get_settings().database_url
    schema = "eval_" + uuid4().hex
    identifier = sql.Identifier(schema)
    with psycopg.connect(url) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
    try:
        scoped = make_conninfo(url, options=f"-c search_path={schema},public")
        migrate(scoped)
        yield KnowledgeStore(scoped)
    finally:
        with psycopg.connect(url) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))


def parse_window(value):
    try:
        strategy, size, overlap = value.split(":")
        config = {"token": TokenChunkingConfig, "character": CharacterChunkingConfig}[strategy]
        return config(chunk_size=int(size), overlap=int(overlap))
    except (KeyError, ValueError) as exc:
        raise argparse.ArgumentTypeError("Use token:128:0 or character:800:0 with valid sizes") from exc


def evaluate_questions(store, dataset, strategy, k):
    rows = []
    for question in dataset.questions:
        response = retrieve(SearchRequest(query=question.question, strategy=strategy, top_k=k), store=store)
        ranked = [(hit.chunk.filename, hit.chunk.page_number) for hit in response.results]
        relevant = {(e.document, e.page): e.grade for e in question.evidence}
        rows.append({
            "id": question.id, "category": question.category,
            "metrics": score_pages(relevant, ranked, k),
            "latency_ms": response.latency_ms,
            "embedding_ms": response.embedding_ms,
            "results": [
                {"document": hit.chunk.filename, "page": hit.chunk.page_number,
                 "chunk_id": hit.chunk.chunk_id, "score": hit.score, "rank": hit.rank}
                for hit in response.results
            ],
        })
    names = {key for row in rows for key in row["metrics"]}
    averages = {
        name: mean(row["metrics"][name] for row in rows if name in row["metrics"])
        for name in sorted(names)
    }
    return {
        "strategy": strategy, "k": k, "macro": averages,
        "median_latency_ms": median(row["latency_ms"] for row in rows), "questions": rows,
    }


def run(args):
    path = args.dataset or DATASETS / f"{args.split}.json"
    dataset, digest = load_dataset(path, args.split, args.allow_provisional)
    documents = load_documents(dataset, args.pdf_dir)
    encoder = create_embedding_service()
    profile = encoder.profile
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": digest, "split": dataset.split, "review_status": dataset.review_status,
        "documents": {name: doc.sha256 for name, doc in documents.items()},
        "answerable": sum(bool(q.evidence) for q in dataset.questions),
        "unanswerable": sum(not q.evidence for q in dataset.questions),
        "model": profile.model, "revision": profile.revision, "dimensions": profile.dimensions,
        "preprocessing": profile.preprocessing, "batch_size": get_settings().embedding_batch_size,
        "rrf_constant": RRF_CONSTANT, "hybrid_min_depth": HYBRID_DEPTH,
        "versions": {name: version(name) for name in ("pymupdf", "tokenizers", "fastembed", "onnxruntime")},
        "runs": [],
    }
    for config in args.windows:
        with isolated_store() as store:
            count = 0
            for doc in documents.values():
                chunks = chunk_document(doc, config)
                batch = encoder.embed_batch([chunk.text for chunk in chunks])
                store.save(doc, chunks, batch)
                count += len(chunks)
            report["runs"].append({
                "unit": "token" if isinstance(config, TokenChunkingConfig) else "character",
                **config.model_dump(), "chunks": count,
                "evaluations": [
                    evaluate_questions(store, dataset, strategy, k)
                    for strategy in args.strategies for k in args.k
                ],
            })
    return report


def main():
    parser = argparse.ArgumentParser(description="Compare retrieval against page-level evidence.")
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--split", choices=("development", "holdout"), default="development")
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--windows", type=parse_window, nargs="+", default=[TokenChunkingConfig()])
    parser.add_argument("--strategies", choices=STRATEGIES, nargs="+", default=STRATEGIES)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(k < 1 or k > 100 for k in args.k):
        parser.error("K must be between 1 and 100")
    if args.output.exists():
        parser.error("Choose a new output path to preserve earlier measurements")
    try:
        report = run(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    except (ValueError, OSError, RuntimeError, psycopg.Error) as exc:
        parser.error(str(exc))
    print(f"{report['review_status']} {args.split} results saved to {args.output}")


if __name__ == "__main__":
    main()
