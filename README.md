# ModuleAtlas

ModuleAtlas is an MSc project investigating academic knowledge retrieval and source citation. The local FastAPI backend provides PDF indexing, health checks and mock chat. A shared CLI and API pipeline extracts native text, creates page-preserving token chunks and saves MiniLM embeddings in PostgreSQL.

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

## Index a PDF

After starting the database and applying migrations, run this command from the backend directory. Substitute your own PDF path and metadata.

```sh
uv run python -m scripts.index_pdf "/path/to/lecture.pdf" --module "Smart Systems" --week 5 --document-type slides
```

The equivalent upload is available through Swagger at http://127.0.0.1:8000/docs after starting the API with `uv run uvicorn app.main:app`. From another terminal run

```sh
curl -F "file=@/path/to/lecture.pdf" -F "module=Smart Systems" -F "week=5" -F "document_type=slides" http://127.0.0.1:8000/api/v1/documents
```

Both commands wait for completion and return JSON with status, fingerprint, filename, page and chunk counts, generated embeddings, model revision, dimensions and timings. Total processing time starts at local file validation and excludes HTTP transfer and upload staging. The server removes temporary files after processing. Use `scripts.ingest_pdf` for extraction diagnostics without storage.

| CLI option | Multipart field | Default |
|---|---|---|
| --module, --week, --title, --document-type | module, week, title, document_type | Unset |
| --chunk-size | chunk_size | 128 content tokens (1–254) |
| --overlap | overlap | 0, smaller than chunk size |
| --replace | replace | false |

A repeat with identical metadata, chunk IDs and model configuration returns `duplicate` and skips inference. The pipeline still extracts and chunks the PDF to verify those IDs. Concurrent first imports can both compute embeddings, but the transaction commits one copy. Changes to metadata or configuration require explicit replacement. Supply all desired metadata when replacing, since omitted fields become unset. New PDF bytes create a new fingerprint.

The CLI exits nonzero on failure. The API returns HTTP 409 for conflicts, 422 for invalid PDFs, missing native text or invalid options, and 503 for unavailable storage or model resources.

### Storage service

Use `store.search(encoder.embed(question), top_k=3)` with an instance of the store and the embedding provider to obtain ranked passages with source offsets.

The store keeps one active chunk set per SHA-256 fingerprint. It retains the first filename when identical bytes are renamed. Concurrent writes for the same fingerprint are serialized. An identical save returns `duplicate`. Use `store.save(document, chunks, batch, replace=True)` to atomically replace a previous configuration. A failed replacement rolls back. Calling `store.delete(document.document_id)` removes the document and its chunks and vectors.

The database stores extracted passages, source metadata and vectors locally. Search matches the model name, revision, dimensions and preprocessing before ranking. Metadata indexes narrow the candidates. Exact search scans compatible vectors and breaks ties by chunk ID. Approximate indexing is deferred until retrieval evaluation warrants it.

## Search indexed documents

From the backend directory, apply `uv run python -m scripts.migrate` to add the keyword index to existing chunks. Start `uv run uvicorn app.main:app` and try POST /api/v1/search in Swagger or from a second terminal.

```sh
curl -sS http://127.0.0.1:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"What is a star topology?","strategy":"hybrid","top_k":3,"module":"Smart Systems","week":"5"}'
```

Omit the optional filters to search across the library. Module, week and document_id (the lowercase SHA-256 fingerprint) are exact matches applied together before ranking. The default top_k is 5, with a permitted range of 1–100. Query text must contain 1–2,000 characters after trimming. Modes that embed the query also enforce MiniLM's 254-content-token limit.

| Strategy | Ranking | Score |
|---|---|---|
| keyword (default) | PostgreSQL English full-text search, requiring all surviving terms | Cover density from ts_rank_cd |
| vector | Exact pgvector search within the query model's compatible embedding space | Cosine similarity |
| hybrid | Reciprocal Rank Fusion over both rankings in one database snapshot | Sum of 1 / (60 + rank) for each list containing the chunk |

Hybrid considers up to max(50, top_k) candidates per method. It merges duplicate chunk IDs and returns each contributing rank. Equal scores use ascending chunk ID for reproducibility. Keyword search works without loading MiniLM. English stemming and stop-word removal can yield an empty keyword result. Vector search can return weak matches even for unrelated queries.

Each result includes rank, score and the source chunk with its text, filename, one-based page, metadata and character offsets. Scores have different meanings across methods. The response reports service latency including query encoding, database connection, search and fusion, excluding HTTP transfer. Where applicable it also reports the model revision and embedding time. Search returns passages without generating an answer.

## Evaluate retrieval

The evaluation runner builds a temporary PostgreSQL schema per chunking configuration and drops it after use. It calls the same retrieval service as the API. The configured database role needs permission to create schemas. Start the database, run migrations and cache MiniLM as described above. From backend, supply a directory containing the exact PDF versions listed in the development manifest.

```sh
HF_HUB_OFFLINE=1 uv run --offline python -m scripts.evaluate_retrieval \
  --pdf-dir ../data/raw --allow-provisional \
  --windows character:800:0 token:128:0 token:32:0 token:32:8 \
  --strategies keyword vector hybrid --k 1 3 5 \
  --output ../data/evaluation/development-smoke.json
```

Each window specifies unit, size and overlap. Choose a fresh output filename per run. JSON results include dataset and source fingerprints, model configuration, individual rankings, per-question scores, macro averages and latency. Files under data are ignored by Git. The runner reads only listed source files. Module labels describe questions and documents. Retrieval searches the full manifest corpus.

### Review the evidence before research use

The development manifest in research/evaluation/retrieval/development.json contains AI-generated drafts. For each question, check the original slides, wording, difficulty, supporting evidence and all acceptable one-based pages. For an unanswerable question, verify that the whole corpus lacks the answer and leave evidence empty. Each evidence entry can carry a relevance grade from 1 to 3, defaulting to 1. Record the human review in origin and change review_status to reviewed only after verification. Omit --allow-provisional for reviewed runs.

The holdout manifest is an empty template. Prepare independent questions and review them before using --split holdout with a frozen configuration. The runner rejects provisional holdout data and questions sharing an ID or exact case-insensitive wording with the checked-in development set. Check paraphrases manually. A separate manifest can be supplied with --dataset.

### Scoring convention

K counts retrieved chunks. A source page earns credit once, at its first occurrence within K. Repeated chunks retain their rank positions. Recall divides distinct relevant pages found by all labelled relevant pages. Precision divides by K even for short result lists. Hit rate measures at least one match. MRR averages the reciprocal rank of the first match, using zero on a miss. nDCG uses exponential gains and logarithmic rank discounts. Metrics are averaged across answerable questions. Unanswerable questions contribute only to the empty-result rate. Inspect individual rankings for false matches. A page match alone cannot establish that a retrieved excerpt contains the answer.

## Ask questions with local citations

The indexed passages provide the evidence for `POST /api/v1/ask`. This endpoint uses Ollama through the existing LLM provider interface. On macOS, install Ollama once with `brew install ollama`. Start it in a terminal with cloud features disabled.

```sh
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

In a second terminal, run `ollama pull qwen2.5:3b` once (about 1.9 GB). Start PostgreSQL, apply migrations and index your documents as above. From backend, run `uv sync --locked` and `uv run uvicorn app.main:app`. Use Swagger or send a JSON request from another terminal.

```sh
curl -sS http://127.0.0.1:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"Which device can act as network coordinator, FFD or RFD?","module":"Smart Systems","strategy":"hybrid","top_k":5}'
```

The request accepts the search filters and defaults to hybrid retrieval with five candidates. The default response allows one cited claim. Set `max_claims` from 1 to 5 for comparisons. The service packs complete passages in rank order, skips identical text and passages under four words, and budgets UTF-8 bytes conservatively for the default Qwen model. The 8,192-token context reserves 512 tokens for output and 128 for chat formatting. The system instruction treats document text as untrusted. Each generated claim must reference a numbered passage and supply an exact quote. The server checks the quote against the source, allowing whitespace differences, then returns the original excerpt with page-relative character offsets. A second local call reviews each statement against its quote and the question. The same model can make mistakes in both roles. Inspect the excerpts to judge whether they fully support the generated statements. The four-word minimum suppresses short headings and can omit useful short definitions.

| Status | Meaning |
|---|---|
| answered | All claims have matching source excerpts. Citation numbers map to the citations array. |
| insufficient_evidence | No passage fit the context, the model returned no claims or the reviewer rejected a claim. |
| unverified | The model returned an invalid draft, unknown source or unmatched quote. The draft is withheld. |

The response includes retrieval, draft generation, verification and end-to-end latency. Token totals include the draft and all review calls. HTTP 503 indicates unavailable dependencies or incomplete generation. The regular chat route defaults to the mock provider. Settings for the answer route are in backend/.env.example. The Ollama client only connects to the loopback port. The mock provider is for software tests.

With local models cached and both services running, execute the complete suite from backend.

```sh
RUN_OLLAMA_TESTS=1 RUN_DB_TESTS=1 RUN_LOCAL_EMBEDDINGS=1 HF_HUB_OFFLINE=1 uv run --offline python -m unittest discover -s tests
```
