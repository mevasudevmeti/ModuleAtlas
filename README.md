# ModuleAtlas

ModuleAtlas is an MSc project investigating academic knowledge retrieval and source citation. The local FastAPI backend provides a health endpoint and mock chat. Offline Python services extract native PDF text and produce page-preserving chunks for future retrieval experiments.

## Local setup

From the repository root, install the locked dependencies with uv and start the API.

```sh
cd backend
uv sync --locked
uv run uvicorn app.main:app
```

Open http://127.0.0.1:8000/docs to try the API. The default mock provider runs locally without credentials.

## Inspect a document

Run from the backend directory, substituting the path to a local PDF.

```sh
uv run python -m scripts.ingest_pdf "/path/to/lecture.pdf"
uv run python -m scripts.inspect_chunks "/path/to/lecture.pdf" --chunk-size 800 --overlap 0
uv run python -m unittest discover -s tests -v
```

The inspector emits JSON with page and chunk counts and each passage's source. The chunking service takes an IngestedDocument, including any metadata supplied at ingestion. Document IDs are SHA-256 fingerprints of the original file. Page numbers start at one and chunk indices start at zero across the document. The start and end offsets index the extracted page string in Python characters, with the end excluded.

The fixed-character-v1 baseline defaults to 800 characters with zero overlap. Overlap repeats characters between adjacent windows on the same page. Blank windows are skipped and short passages are kept. Chunk IDs include the strategy, configuration, document fingerprint, page, offsets and exact text. Identical inputs reproduce the same IDs even after renaming a file.

## Token-aware chunking

Run these commands from the backend directory after `uv sync --locked`. The first token run downloads only the pinned all-MiniLM-L6-v2 tokenizer from Hugging Face. The PDF is processed locally. Once the tokenizer is cached, the second command works offline.

```sh
uv run python -m scripts.inspect_chunks "/path/to/lecture.pdf" --strategy token
HF_HUB_OFFLINE=1 uv run --offline python -m scripts.inspect_chunks "/path/to/lecture.pdf" --strategy token --chunk-size 32 --overlap 8
```

Use `--strategy character` for the original default. With `--strategy token`, size and overlap count WordPiece tokens. The default is 128 content tokens with zero overlap. Valid sizes are 1–254, reserving two of MiniLM's 256 positions for special tokens. Overlap must be nonnegative and smaller than the size.

Each fixed-token-v1 chunk records the tokenizer revision and its standalone content-token count. Offsets still refer to the extracted page string. Spaces between windows belong to the preceding excerpt. A word fragment can tokenize differently in isolation, so the service checks the final count and shortens a window if needed. Overlap uses the previous window's trailing token positions and may shrink to ensure forward progress. Blank pages and pages with no encodable tokens yield no chunks.

## Local embeddings

From the backend directory, run `uv sync --locked` and then the inspector. The first run downloads the pinned MiniLM tokenizer, configuration and ONNX weights (about 90 MB) to the Hugging Face cache. PDF text and queries stay on the machine.

```sh
uv run python -m scripts.inspect_embeddings "/path/to/lecture.pdf" --query "What is a star topology?"
HF_HUB_OFFLINE=1 RUN_LOCAL_EMBEDDINGS=1 uv run --offline python -m unittest discover -s tests -v
```

The inspector uses 128-token chunks without overlap. It prints vector counts, dimensions, model revision, preprocessing and timings. Vectors are held in memory. The offline test command enables the real-model integration test. The default test suite uses mocks for embeddings.

The factory reads `EMBEDDING_PROVIDER=local` and `EMBEDDING_BATCH_SIZE=16` from settings. FastEmbed runs all-MiniLM-L6-v2 on CPU with mean pooling and L2 normalization. Use the same service for queries and documents.

```python
from app.services.embeddings.factory import create_embedding_service

service = create_embedding_service()
query_vector = service.embed("What is a star topology?").vectors[0]
passages = service.embed_batch([chunk.text for chunk in chunks])
for chunk, vector in zip(chunks, passages.vectors, strict=True):
    print(chunk.chunk_id, len(vector))
```

Each vector has 384 components. The service rejects blank inputs and sequences exceeding 254 content tokens. A batch retains input order. Its latency covers FastEmbed encoding and conversion to Python lists, excluding model loading and preliminary length checks. The latency applies to the entire call, including any internal batches.

## PostgreSQL and pgvector

Start Docker Desktop and run these commands from the repository root.

```sh
docker compose up -d --wait db
cd backend
uv sync --locked
uv run python -m scripts.migrate
RUN_DB_TESTS=1 uv run python -m unittest discover -s tests -v
```

Compose starts PostgreSQL 17 with pgvector 0.8.1 on 127.0.0.1 port 5433. Its named volume retains data across restarts. Run `docker compose stop db` to stop it. The local development defaults match the DATABASE_URL in backend/.env.example. To customise a fresh instance, set POSTGRES_PORT and POSTGRES_PASSWORD in the Compose environment and update DATABASE_URL in backend/.env accordingly. Each numbered SQL migration runs once. Add a new migration when changing a deployed schema.

The integration tests create and remove randomly named schemas in the configured local database. The complete suite with cached MiniLM weights runs with `RUN_DB_TESTS=1 RUN_LOCAL_EMBEDDINGS=1 HF_HUB_OFFLINE=1 uv run --offline python -m unittest discover -s tests -v`.

### Storage service

From the backend directory, the following Python example stores a lecture and prints the three closest passages by exact cosine similarity.

```python
from pathlib import Path
from app.models.document import DocumentMetadata
from app.services.document_ingestion import DocumentIngestionService
from app.services.document_chunking import TokenChunkingConfig, chunk_document
from app.services.embeddings.factory import create_embedding_service
from app.services.knowledge_store import KnowledgeStore

document = DocumentIngestionService().ingest_pdf(
    Path("/path/to/lecture.pdf"),
    DocumentMetadata(module="Smart Systems", week="5", document_type="slides"),
)
store = KnowledgeStore()
encoder = create_embedding_service()
if not store.contains(document.document_id):
    chunks = chunk_document(document, TokenChunkingConfig())
    batch = encoder.embed_batch([chunk.text for chunk in chunks])
    print(store.save(document, chunks, batch))

for hit in store.search(encoder.embed("What is a star topology?"), top_k=3):
    print(hit.chunk.filename, hit.chunk.page_number, hit.score, hit.chunk.text)
```

The store keeps one active chunk set per SHA-256 fingerprint. It retains the first filename when identical bytes are renamed. Concurrent writes for the same fingerprint are serialized. An identical save returns `duplicate`. Use `store.save(document, chunks, batch, replace=True)` to atomically replace a previous configuration. A failed replacement rolls back. Calling `store.delete(document.document_id)` removes the document and its chunks and vectors.

The database stores extracted passages, source metadata and vectors locally. Search matches the model name, revision, dimensions and preprocessing before ranking. Metadata indexes narrow the candidates. Exact search scans compatible vectors and breaks ties by chunk ID. Approximate indexing is deferred until retrieval evaluation warrants it.
