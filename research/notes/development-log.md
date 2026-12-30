# ModuleAtlas Development & Research Log

### Objective

Initialise the ModuleAtlas backend and establish a reproducible project structure.

### Implementation

- Created the ModuleAtlas Git repository.
- Created separate backend, research, and documentation areas.
- Standardised the backend on Python 3.12.
- Added dependency management using uv.
- Added FastAPI.
- Created the initial API application.
- Added a `/health` endpoint.
- Confirmed automatic OpenAPI/Swagger documentation.

### Current Architecture

Client → FastAPI → API Route → JSON Response

### Research Notes

No retrieval or generative AI functionality has been introduced yet.

This initial version provides the software foundation on which later baseline and experimental retrieval approaches will be implemented and evaluated.

### Chat API Baseline

Implemented the initial `/api/v1/chat` endpoint using typed Pydantic request and response models.

The current chat service uses a deterministic placeholder response and contains no LLM or retrieval functionality.

This establishes a baseline API workflow that can be tested independently before introducing generative or retrieval-based components.

Current request flow:

Client → FastAPI → Pydantic Validation → Chat Service → Typed Response

### LLM Provider Abstraction

Introduced an abstract LLM service interface so that ModuleAtlas is not coupled to a specific foundation model provider.

A deterministic mock implementation is currently used while AWS Bedrock account verification is pending.

The abstraction standardises generation output using:

- generated text
- model identifier
- input token count
- output token count
- inference latency

This design will allow different foundation models and configurations to be evaluated without changing the surrounding application architecture.

### Configuration and Provider Selection

Moved runtime configuration outside application code using typed
Pydantic settings.

The LLM provider, AWS region, AWS profile, and Bedrock model identifier
are now externally configurable.

Introduced an LLM factory that selects the provider implementation from
runtime configuration.

This allows model/provider configurations to be changed without modifying
the surrounding application logic, supporting repeatable comparative
experiments.

### PDF Ingestion Baseline

Implemented native PDF text extraction using PyMuPDF.

Documents are processed page-by-page while preserving:

- document filename
- SHA-256 document fingerprint
- one-based page number
- extracted page text
- page count

No OCR, chunking, embeddings, retrieval, or generative AI are
included in the current ingestion baseline.

Text extraction currently uses PyMuPDF native text extraction with
coordinate-based sorting enabled.

This establishes a provenance-preserving document representation for
later retrieval and citation experiments.

### Initial Extraction Quality Observation

Testing against `L4_W5_Connectivity.pdf` demonstrated that the
presence of extracted text is not sufficient to determine successful
page extraction.

All 18 pages contained some native text, producing a nominal extraction
rate of 100%. However, several visually rich slides contain diagrams,
tables, or graphical information for which only the page heading or a
small amount of text is available through native PDF text extraction.

Therefore, subsequent ingestion evaluation will distinguish between
empty pages, sparse pages, and text-rich pages rather than relying only
on the presence or absence of extracted text.

This motivates investigation of enhanced extraction approaches for
visual or structurally complex academic material.

### Sparse Page Detection

A simple page-level extraction heuristic was introduced using extracted
character count.

Pages containing no extracted characters are classified as `empty`.

Pages containing between 1 and 49 characters are classified as `sparse`.

Pages containing 50 or more characters are currently classified as
`text-rich`.

On the initial Smart Systems lecture document, 7 of 18 pages were
classified as sparse.

Manual inspection indicates that several sparse pages contain substantial
visual information such as diagrams and tables despite containing little
extractable native text.

The sparse threshold is therefore treated as a triage heuristic rather
than a measure of extraction correctness. Its effectiveness will need to
be evaluated against manually reviewed pages.

### Extraction Quality Ground Truth

Created the first manually labelled extraction-quality dataset using
the Smart Systems Wireless Connectivity lecture.

Each page was reviewed to determine whether native text extraction
adequately preserved the meaningful teaching content.

Pages requiring additional processing were labelled according to
the dominant missing information type, including diagrams, tables,
and other visual content.

The initial character-count-based sparse-page heuristic will be
evaluated against this ground truth using precision, recall, and
accuracy.

Recall is considered particularly important because a false negative
allows incomplete source content to enter the downstream retrieval
pipeline.

Baseline H1 — Character-count heuristic

Threshold: < 50 characters

Precision: 1.000
Recall:    0.636
Accuracy:  0.778

F1 score:  ≈ 0.778

Specificity = TN / (TN + FP)
            = 7 / 7
            = 1.000

Meaning we correctly left all genuinely adequate pages alone.
So the heuristic is: Very conservative: when it flags something, it's right—but it misses too many visually problematic pages.

### Character Threshold Experiment

Character-count thresholds from 25 to 250 were evaluated against the
manually labelled extraction-quality dataset.

The 125-character threshold produced the strongest balanced result:

- Precision: 0.818
- Recall: 0.818
- F1: 0.818
- Accuracy: 0.778

Increasing the threshold to 200 improved recall to 0.909 but reduced
precision to 0.714.

These results indicate that character count alone presents a
precision-recall trade-off and may not reliably identify pages containing
meaningful visual information.

The 125-character threshold is retained as a development baseline rather
than a final threshold because the current evaluation contains only one
18-page document.

The next experiment introduces visual-layout signals such as embedded
image count and vector drawing count.

### Extraction Heuristic Validation

The extraction heuristics were evaluated unchanged on a second
26-page Smart Systems lecture document.

Character threshold < 50:
- Precision: 0.000
- Recall: 0.000
- F1: 0.000
- Accuracy: 0.577

Character threshold < 125:
- Precision: 0.750
- Recall: 0.273
- F1: 0.400
- Accuracy: 0.654

Multi-signal heuristic v1:
- Precision: 0.733
- Recall: 1.000
- F1: 0.846
- Accuracy: 0.846

The character-only heuristics generalised poorly because visually
significant pages could still contain substantial extracted text.

The multi-signal heuristic maintained perfect recall on the validation
document, although four false positives reduced precision.

This suggests that visual-structure features improve detection of pages
requiring enhanced extraction, but raw image and drawing counts are not
sufficient to determine whether visual content is semantically important.

### Multi-Signal Extraction Heuristic v2

A second multi-signal heuristic was evaluated after introducing
template-filtered image metrics and vector-layout features.

Development PDF 1:
- Precision: 0.846
- Recall: 1.000
- F1: 0.917
- Accuracy: 0.889

Development PDF 2:
- Precision: 0.846
- Recall: 1.000
- F1: 0.917
- Accuracy: 0.923

Compared with multi-signal v1 on PDF 2, v2 reduced false positives
from 5 to 2 while preserving zero false negatives.

Character-count-only approaches generalised poorly, particularly on
the second document where visually significant pages frequently
contained substantial native text.

Because v2 was designed after inspecting both documents, these results
are treated as development results rather than independent validation.

A third document with a different visual/template style will be used
for validation without modifying the heuristic.

### Third-Document Validation and Vector Template Detection

A third document, `Project_Planning_Lecture.pdf`, was selected to test
the heuristic against a different module, lecturer style, and presentation
template.

The document contained 37 pages and included a mixture of:

- conventional text slides
- tables
- infographics
- mind maps
- diagrams
- timelines
- Gantt charts

Initial evaluation of the multi-signal heuristic produced:

- Precision: 0.189
- Recall: 1.000
- F1: 0.318
- Accuracy: 0.189

Although all pages requiring enhanced extraction were detected, all
30 pages that did not require enhanced extraction were incorrectly
flagged.

Inspection of the extracted PDF features showed that
`largest_drawing_cluster_coverage` was equal to `1.000` on almost every
page.

Further investigation identified a full-page white vector rectangle
repeated on all 37 pages, together with several header and decorative
vector elements repeated on 36 of 37 pages.

These repeated elements were part of the presentation template rather
than meaningful page-specific content.

This demonstrated that vector drawing features can be affected by
presentation templates in the same way as raster image features.

### Vector Template Filtering

Document-level template detection was extended to vector drawings.

Each vector drawing is represented using a lightweight signature based on:

- normalised bounding box coordinates
- drawing type
- fill colour
- line colour
- line width
- number of drawing operations

Drawing signatures appearing on at least 80% of document pages are
classified as probable template elements.

The ingestion pipeline now preserves both raw and template-filtered
drawing features:

- total drawing count
- template drawing count
- meaningful drawing count
- total drawing cluster count
- meaningful drawing cluster count
- largest raw drawing cluster coverage
- largest meaningful drawing cluster coverage

After template filtering, ordinary slides in the third document typically
contained zero meaningful drawings, while pages containing page-specific
tables, timelines and diagrams retained their visual features.

This reduced the number of false positives caused by repeated
presentation design elements.

### Small Decorative Image Filtering

Evaluation of the third document showed that image count alone was also
too sensitive.

Several normal text slides contained multiple small icons or decorative
images while containing no semantically important visual information.

Examples included pages containing several images where the largest image
covered less than approximately 1% of the page.

The multi-signal rule was therefore refined so that multiple images are
only treated as evidence of visual importance when at least one image has
a minimum page coverage.

The relevant condition became:

`meaningful_image_count >= 2 AND largest_meaningful_image_coverage >= 0.02`

This retained detection of pages containing multiple meaningful visual
elements while reducing false positives caused by small decorative
graphics.

### Refined Multi-Signal Heuristic Results

After raster template filtering, vector template filtering, and small-image
filtering, the refined multi-signal heuristic produced the following
development results.

`L4_W5_Connectivity.pdf`

- Precision: 0.917
- Recall: 1.000
- F1: 0.957
- Accuracy: 0.944

`W2_IoT systems architecture22.pdf`

- Precision: 0.917
- Recall: 1.000
- F1: 0.957
- Accuracy: 0.962

`Project_Planning_Lecture.pdf`

- Precision: 0.700
- Recall: 1.000
- F1: 0.824
- Accuracy: 0.919

The third document improved from 13 false positives to 3 while retaining
zero false negatives.

These results show that filtering document-level visual templates and
small decorative images significantly improves the precision of the
heuristic.

However, all three documents influenced the design of the heuristic and
are therefore treated as development data rather than independent
validation data.

### Unseen Holdout Evaluation

A fourth document, `Student_Service_Portal_Presentation.pdf`, was selected
as an untouched holdout document.

This presentation differed significantly from the previous documents.

It contained:

- 11 pages
- no meaningful raster images
- approximately 1,500 to 3,000 extracted characters per page
- architecture diagrams
- workflow diagrams
- entity relationships
- structured endpoint and configuration layouts
- predominantly vector-based visual content

Five pages were manually labelled as requiring enhanced extraction because
important relationships or spatial structure were not adequately
represented by native text extraction.

The frozen multi-signal heuristic was then evaluated without modification.

Results:

- TP: 1
- FP: 1
- TN: 5
- FN: 4
- Precision: 0.500
- Recall: 0.200
- F1: 0.286
- Accuracy: 0.545

Both character-count baselines achieved zero recall because every page
contained a large amount of native extractable text.

### Holdout Finding

The holdout experiment demonstrated an important limitation of the
hand-engineered extraction heuristic.

Pages can contain large amounts of correctly extracted text while still
losing important semantic relationships expressed through:

- arrows
- spatial positioning
- architecture connections
- workflows
- entity relationships
- diagram structure

The experiment also showed that visual size alone is not a reliable
indicator of semantic importance.

Some meaningful architecture and workflow diagrams occupied relatively
small areas of the page, while some visually large structured layouts
were already sufficiently represented by extracted text.

Therefore, character count, image count, drawing count, and visual
coverage cannot reliably determine whether native extraction preserves
the complete semantic meaning of every academic document.

### Extraction Baseline Decision

Further development of increasingly complex custom PDF visual heuristics
was stopped at this stage.

The current extraction pipeline will be retained as a reproducible
baseline rather than extended into a complete custom visual-document
understanding system.

The baseline now includes:

- native PyMuPDF text extraction
- SHA-256 document provenance
- page-level extraction statistics
- manually labelled extraction-quality ground truth
- raster image template filtering
- vector drawing template filtering
- meaningful image and drawing features
- character-count baselines
- multi-signal extraction heuristics
- development-set evaluation
- independent holdout evaluation
- documented failure cases

The holdout failure is intentionally retained as part of the research
evidence because it demonstrates the limitations of manually engineered
document-complexity rules.

### Future Enhanced Extraction Approach

Future experiments will compare the lightweight native-extraction baseline
against an enhanced multimodal document-processing approach using Amazon
Bedrock once Bedrock access is available.

The purpose of the comparison will not be to reproduce Bedrock document
understanding functionality manually.

Instead, ModuleAtlas will evaluate whether enhanced multimodal parsing
improves downstream:

- retrieval quality
- answer quality
- grounding
- citation accuracy
- latency
- token usage
- processing cost

This creates a more useful research comparison between a lightweight,
low-cost native extraction pipeline and a more capable managed
multimodal extraction approach.

### Extraction Phase Conclusion

The extraction investigation demonstrated that native PDF extraction is
sufficient for many text-oriented academic pages but can lose important
information when meaning depends on visual or spatial relationships.

Simple character-count heuristics generalised poorly.

Adding visual features improved detection on development documents, while
template filtering significantly reduced false positives caused by
presentation backgrounds and repeated decorative elements.

However, the independent holdout document showed that manually engineered
visual-complexity heuristics still fail on dense vector diagrams where
text extraction succeeds but structural meaning is lost.

The extraction phase is therefore considered complete as a baseline
experiment.

The next development stage will focus on document chunking, embeddings,
vector storage, retrieval, and downstream RAG evaluation rather than
further optimisation of custom PDF parsing rules.
### 2026-12-07 · Page-preserving character chunking baseline

The objective was to preserve verifiable source passages before introducing tokenisation or retrieval. The starting revision was d4571e3. The health, mock chat and OpenAPI routes returned HTTP 200, and the original ingestion CLI extracted 17 characters on one page and identified the blank second page of a generated PDF. There was no tracked automated test suite. The repository contains the 92 extraction labels but omits the source PDFs. The extraction measurements above are historical. The rules evaluator still prints the refined rule as v2, and the evaluation scripts contain separate ground-truth readers.

The new service consumes the existing ingested page strings. Each fixed-character-v1 chunk records its page, half-open offsets, document metadata, size and overlap. The default size of 800 and overlap of zero are initial experimental settings. They have not been calibrated against retrieval quality.

Five automated tests passed using a generated three-page PDF and controlled text. With size 5 and overlap 2, the eight-character first page produced two chunks, the blank second page produced zero, and the short third page produced one. Tests also exercised Unicode offsets, whitespace, a partial final window, repeatable IDs, invalid parameters and the inspection CLI.

These checks establish provenance and deterministic segmentation. Fixed windows can split words, and a page boundary can separate related evidence. Next, implement token-aware windows against the same extracted page strings and compare strategies against manually reviewed page-level evidence when retrieval is available.

### 2026-12-17 · Token-aware chunking and lecture verification

The objective was to bound embedding inputs while preserving exact page citations. The fixed-token-v1 strategy uses the all-MiniLM-L6-v2 tokenizer at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 with tokenizers 0.22.2. Automatic padding and truncation are disabled. Each source slice is encoded again to check its standalone size.

Local verification used the 18 pages of L4_W5_Connectivity.pdf (2,569 extracted characters). I compared CLI output with a separate ingestion and service run, checked each source slice, verified continuous page coverage and counted tokens with the cached tokenizer. All checks passed. The 800-character baseline reproduced its original chunk IDs.

| Strategy | Size | Overlap | Chunks | Total content tokens including overlap |
|---|---:|---:|---:|---:|
| Character | 800 | 0 | 18 | 492 |
| Token | 128 | 0 | 18 | 492 |
| Token | 32 | 0 | 25 | 492 |
| Token | 32 | 8 | 27 | 564 |

The longest page contained 62 tokens. At size 32, overlap added 72 tokens (14.6%) and two chunks. Seven pages had fewer than 50 extracted characters. A tokenizer cannot recover visual relationships missing from native text. No retrieval scores were measured.

Nine offline tests passed. A separate synthetic 800-token page yielded four windows at size 254, reconstructed exactly and reached 256 tokens including special tokens. Next, use the same model revision for local document and query embeddings and check for truncation before inference.

### 2026-12-17 · Local document and query embeddings

The objective was to produce comparable query and passage vectors locally without silent truncation. FastEmbed 0.10.0 ran the original sentence-transformers/all-MiniLM-L6-v2 ONNX export at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Its tokenizer is shared with the Phase 2 length checks. Both input types use mean pooling, L2 normalization and 384 dimensions. The local CPU provider used two threads and a batch size of 16.

The offline inspector processed 18 default token chunks from L4_W5_Connectivity.pdf and the query “What is a star topology?”. After one warm-up per input type, five repetitions gave median times of 1.59 ms for one query and 43.05 ms for all 18 passages. Timing includes FastEmbed encoding and list conversion. It excludes downloads, model loading, PDF processing and preliminary token validation. These measurements describe one local run on Apple silicon.

All 18 passage vectors had unit length within 0.00001. Comparing each batch result with an individual encoding of its source gave a maximum Euclidean distance of 0.000000822. All 14 tests passed with the offline integration test enabled, including acceptance of 254 content tokens and rejection of 255. Health and mock chat smoke tests also passed.

This verifies vector generation and alignment. Retrieval relevance remains unmeasured. Phase 4 will persist vectors with their source chunk IDs, model revision, dimensions and preprocessing configuration in PostgreSQL with pgvector.

### 2026-12-22 · Persistent storage and exact vector search

The objective was to verify that locally generated embeddings survive a database restart with source provenance intact. The baseline uses PostgreSQL 17, pgvector 0.8.1, a Docker named volume and exact cosine distance. Each fingerprint has one active configuration. Model name, revision, dimensions and preprocessing jointly identify the search space.

The local connectivity lecture used the Phase 3 MiniLM revision, 128-token windows and zero overlap. The module label Smart Systems and week 5 were inferred from the title slide and filename. The initial write inserted 18 chunks and 18 vectors of 384 dimensions. After restarting the database container the fingerprint was present, a repeat save returned duplicate and all 18 retrieved chunks matched the original objects. No source PDF or vector dump was added to Git.

For the smoke query “What is a star topology?”, the first three pages were 15, 16 and 17 with cosine similarities of 0.8457, 0.4782 and 0.3884 before and after restart. Page 15 contains only the extracted title. This single query checks persistence and ranking consistency. It does not establish retrieval quality or answerability.

Four integration tests used temporary schemas and synthetic PDFs. They covered concurrent duplicate writes, deletion and re-ingestion, configuration isolation, exact ordering, invalid provenance and rollback after a failed replacement. The next milestone is to orchestrate ingestion in a repeatable CLI with processing status and timings.

### 2026-12-22 · End-to-end PDF ingestion

The objective was to exercise a single local ingestion path from CLI and multipart upload through extraction, token chunking, MiniLM and transactional storage. The service compares metadata, ordered chunk IDs and embedding configuration before inference. The store repeats the comparison under a fingerprint lock when saving. This protects concurrent writes while keeping model execution outside the transaction.

The CLI recognised the existing connectivity lecture as a duplicate and generated zero vectors. An independent FastAPI TestClient run in a temporary PostgreSQL schema used Smart Systems, week 5, document type slides, 128 content tokens, zero overlap and the pinned Phase 3 MiniLM revision. The first upload indexed 18 pages as 18 chunks and generated 18 vectors of 384 dimensions. Service time was 713.63 ms including 39.43 ms for embedding. The repeat took 493.39 ms and skipped inference. A database count confirmed one document and 18 vectors. These are individual observations excluding upload staging, with model assets already cached. Re-extraction and chunking still cost time on retries.

All 21 tests passed with the database and real model enabled. Synthetic PDF tests covered changed metadata and window settings, explicit replacement, preserved state after failed inference, invalid uploads, blank and encrypted PDFs and temporary file cleanup. Health and mock chat also passed. The next milestone is to compare lexical and vector retrieval through a search API with source filters.

### 2026-12-26 · Keyword, vector and hybrid retrieval

The objective was to expose independently selectable retrieval baselines with shared filters and source provenance. PostgreSQL English full-text search uses plainto_tsquery and ts_rank_cd with a GIN expression index. Exact cosine ranking retains embedding compatibility checks. Reciprocal Rank Fusion combines one-based positions because the raw lexical and cosine scores have different scales. Initial settings were a rank constant of 60 and a minimum candidate depth of 50 per method. These settings have not been tuned.

The smoke query “What is a star topology?” used POST /api/v1/search through FastAPI TestClient on the local Smart Systems week 5 lecture, with 18 MiniLM vectors and top_k 3. After one warm-up per method, five requests per method gave identical page order within each method. The median service times include database connection and applicable query encoding.

| Method | Pages in order | Median ms |
|---|---|---:|
| Keyword | 17, 15 | 6.09 |
| Vector | 15, 16, 17 | 9.11 |
| Hybrid | 15, 17, 16 | 10.17 |

Keyword search matched two passages. Page 15 ranked second lexically and first by cosine, yielding a fused score of 1/62 + 1/61. The available native text on that slide is just the title. These are engineering checks on one previously seen example. No relevance labels or comparative quality conclusions were derived. The next milestone is to prepare manually reviewed page-level evidence for separate development and holdout retrieval evaluation.

All 25 tests passed with local PostgreSQL and the cached model enabled. Coverage includes independent keyword execution, deterministic fusion, deduplication, filter combinations, invalid requests, empty results, embedding isolation and existing ingestion behaviour.

### 2026-12-30 · Provisional development run for page-level retrieval evaluation

The objective was to validate scoring and experiment isolation before human relevance review. The AI-generated development set proposes seven answerable questions and one unanswerable question. Candidate evidence was checked against rendered slides. Human review is pending. The holdout template is empty and no holdout measurements were made.

The corpus contained 81 pages across connectivity, IoT architecture and project planning. Each configuration used a fresh temporary schema, the pinned Phase 3 MiniLM model and all three retrieval methods at K = 1, 3 and 5. The run recorded 288 queries. Source fingerprints and proposed evidence are in the development manifest. The README gives the reproduction command. The local report is data/evaluation/provisional-development.json.

| Window and overlap | Chunks | Keyword Recall@3 | Vector Recall@3 | Hybrid Recall@3 |
|---|---:|---:|---:|---:|
| 800 characters, 0 | 83 | 0.286 | 1.000 | 1.000 |
| 128 tokens, 0 | 83 | 0.286 | 1.000 | 1.000 |
| 32 tokens, 0 | 150 | 0.143 | 0.929 | 0.929 |
| 32 tokens, 8 | 168 | 0.143 | 0.857 | 0.857 |

These values are provisional software checks on seven answerable drafts, with equal weight per question. For dev-03 the overlapping 32-token vector run returned connectivity pages 5, 5 and 4. Only the first page-5 result earned credit. The other required source, architecture page 5, fell outside the top three. For the diagram question a page match can still leave the answer inaccessible in native text. The sample is small, the questions were written with access to the sources and keyword search requires all surviving terms. No configuration was selected on this basis.

All 30 tests passed with local model and database checks enabled. After evaluation, zero experiment schemas remained and the primary library held its original one document and 18 chunks. Next, obtain human review of development questions and evidence and prepare independent holdout judgments before reporting results.

### 2026-12-30 · Local retrieval-augmented answers

The objective was to connect Phase 6 retrieval to a local LLM while retaining verifiable page references. Phase 7 judgments remain provisional. These development checks do not use the holdout set.

The new ask route uses the provider interface and Ollama with Qwen2.5 3B on a 16 GB Apple M5. Default settings use hybrid top five, temperature zero, 8,192 context tokens and 512 output tokens per call. The prompt contains numbered passages as untrusted JSON. The server checks source bounds, matches each quote against original chunk text with whitespace normalization and computes page offsets. A separate call to the same model checks the statement against its quote and the requested fact.

Early runs produced an unsupported diagram-colour statement based on the slide heading. A prompt revision also produced a contradictory coordinator claim despite quoting an explicit negation. The evidence check rejected that contradiction in an isolated probe. Context selection now excludes passages shorter than four words, which can also remove concise definitions. An initial five-claim answer included tangential facts even after review. The default now requests one claim, with up to five available explicitly.

The final offline TestClient smoke run used the indexed Smart Systems connectivity lecture. The coordinator answer identified FFD on page 17 (1,288 ms generation and 1,152 ms review). The MAC answer cited page 5 (1,265 ms generation and 707 ms review). Both returned excerpts matched the extracted page strings at the reported offsets. The diagram colour draft was withheld as unverified. The unsupported 2032 deadline question returned insufficient evidence. The empty-module check skipped generation.

All 38 tests passed with PostgreSQL, local MiniLM and Ollama enabled. The examples above were used to refine the implementation. They cannot establish independent accuracy. Phase 9 should separately measure passage availability, unsupported claims, relevance, citation correctness and abstention with human review.
