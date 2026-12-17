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
